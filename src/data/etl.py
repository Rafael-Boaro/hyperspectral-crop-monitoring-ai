"""ETL: cubo hiperespectral + rótulos -> tabela (parquet) pronta para o LightGBM."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from src.data.indices import compute_indices, resolve_wavelengths
from src.data.loaders import load_cube, load_labels

META_COLS = ["linha", "coluna", "classe", "classe_original"]


def clean_cube(cube: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Converte para float32, troca NaN/±inf por 0, zera valores negativos e aplica a escala."""
    cube = np.asarray(cube, dtype="float32") / np.float32(scale)
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(cube, 0.0, None)


def spatial_mean(cube: np.ndarray, window: int = 3) -> np.ndarray:
    """Média espacial window x window por banda (não mistura bandas)."""
    if window <= 1:
        return cube
    return uniform_filter(cube, size=(window, window, 1), mode="nearest")


def l2_normalize(cube: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalização L2 por pixel: cada espectro (vetor de B bandas) passa a ter norma 1.

    Remove o efeito de brilho/iluminação e mantém só a forma da assinatura espectral.
    Pixels com norma ~0 (ex.: nodata zerado) permanecem como vetor nulo.
    """
    norm = np.linalg.norm(cube, axis=-1, keepdims=True)
    return cube / np.maximum(norm, eps)


def window_stats(arr: np.ndarray, names: list[str], windows: list[int]) -> tuple[np.ndarray, list[str]]:
    """Média e desvio padrão em janelas w x w (por canal) com uniform_filter.

    std = sqrt(E[x^2] - E[x]^2), calculado em float64 e com variância truncada em 0.
    Retorna (H, W, 2 * len(windows) * C) e os nomes `<canal>_mean<w>` / `<canal>_std<w>`.
    """
    arr64 = arr.astype("float64")
    out, out_names = [], []
    for w in windows:
        mean = uniform_filter(arr64, size=(w, w, 1), mode="nearest")
        mean_sq = uniform_filter(arr64 ** 2, size=(w, w, 1), mode="nearest")
        std = np.sqrt(np.clip(mean_sq - mean ** 2, 0.0, None))
        out += [mean, std]
        out_names += [f"{n}_mean{w}" for n in names] + [f"{n}_std{w}" for n in names]
    return np.concatenate(out, axis=-1).astype("float32"), out_names


def pca_cube(cube: np.ndarray, n_components: int, max_fit_pixels: int = 200_000, seed: int = 42):
    """PCA (não supervisionada) sobre os espectros: (H, W, B) -> (H, W, n_components).

    Ajustada nos pixels da cena (subamostra determinística se a cena for grande); não usa rótulos.
    Retorna (componentes, razão_de_variância_explicada).
    """
    from sklearn.decomposition import PCA

    H, W, B = cube.shape
    X = cube.reshape(-1, B)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(len(X), size=min(len(X), max_fit_pixels), replace=False)
    pca = PCA(n_components=n_components, random_state=seed).fit(X[fit_idx])
    comps = pca.transform(X).reshape(H, W, n_components)
    return comps.astype("float32"), pca.explained_variance_ratio_


def build_feature_cube(cfg: dict) -> tuple[np.ndarray, list[str], dict]:
    """Cubo (H, W, B) -> cubo de features (H, W, F), tudo com o cubo ainda 3D.

    Etapas:
      1. limpeza (NaN/inf/negativos) e escala de reflectância;
      2. índices espectrais (NDVI, NDWI, NDREI, SAVI) calculados sobre a reflectância limpa
         (SAVI não é invariante à escala, por isso não usa o cubo normalizado);
      3. normalização L2 por pixel nas bandas + média espacial das bandas (preprocess.spatial_mean_window);
      4. PCA (n_components) sobre as bandas normalizadas;
      5. média e desvio padrão em janelas (preprocess.window_sizes) dos índices e dos componentes.

    Também usado por predict_map para prever a cena inteira.
    """
    pre = cfg["preprocess"]
    windows = list(pre.get("window_sizes", [3, 5]))
    n_pc = int(pre.get("pca_components", 5))

    cube = load_cube(cfg["input"])
    wavelengths = resolve_wavelengths(cfg["wavelengths"], cube.shape[2])
    cube = clean_cube(cube, cfg["input"].get("reflectance_scale", 1.0))

    idx_cube, idx_names, chosen = compute_indices(cube, wavelengths, cfg)
    idx_cube = np.nan_to_num(idx_cube, nan=0.0, posinf=0.0, neginf=0.0)

    bands = l2_normalize(cube)
    pcs, var_ratio = pca_cube(bands, n_pc, seed=42)
    pc_names = [f"pc{i + 1}" for i in range(n_pc)]

    texture_src = np.concatenate([idx_cube, pcs], axis=-1)
    texture_names = idx_names + pc_names
    tex, tex_names = window_stats(texture_src, texture_names, windows)

    bands = spatial_mean(bands, pre.get("spatial_mean_window", 3))
    band_names = [f"b{i + 1:03d}_{wavelengths[i]:.0f}nm" for i in range(cube.shape[2])]

    full = np.concatenate([bands, texture_src, tex], axis=-1)
    names = band_names + texture_names + tex_names
    info = {
        "wavelengths_nm": wavelengths.tolist(),
        "chosen_bands": chosen,
        "pca_explained_variance_ratio": [float(v) for v in var_ratio],
        "feature_groups": {
            "bandas_l2": len(band_names),
            "indices_e_pcs_pixel": len(texture_names),
            "textura_janelas": len(tex_names),
        },
    }
    return full.astype("float32"), names, info


def run_etl(cfg: dict) -> pd.DataFrame:
    gt = load_labels(cfg["input"])
    features, names, info = build_feature_cube(cfg)
    H, W, F = features.shape
    if gt.shape != (H, W):
        raise ValueError(f"Rótulos {gt.shape} e cubo {(H, W)} têm grades diferentes.")

    # Achata (H, W, F) -> (H*W, F) preservando linha/coluna.
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    df = pd.DataFrame(features.reshape(-1, F), columns=names)
    df.insert(0, "coluna", cols.ravel().astype("int32"))
    df.insert(0, "linha", rows.ravel().astype("int32"))
    df["classe_original"] = gt.ravel().astype("int32")

    df = df[df["classe_original"] > 0].reset_index(drop=True)  # descarta fundo / sem rótulo
    original_ids = sorted(df["classe_original"].unique().tolist())
    mapping = {orig: new for new, orig in enumerate(original_ids)}  # -> 0..N-1
    df["classe"] = df["classe_original"].map(mapping).astype("int32")
    df = df[["linha", "coluna", "classe", "classe_original"] + names]

    out = Path(cfg["paths"]["dataset"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    meta = {
        "shape_hw": [H, W],
        "n_features": len(names),
        "feature_names": names,
        "class_mapping_original_to_index": {str(k): v for k, v in mapping.items()},
        "n_classes": len(mapping),
        "n_labeled_pixels": int(len(df)),
        **info,
    }
    Path(cfg["paths"]["meta"]).write_text(json.dumps(meta, indent=2))
    print(f"[etl] cubo {H}x{W}x{F} features | {len(df)} pixels rotulados | {len(mapping)} classes")
    print(f"[etl] bandas dos índices: {info['chosen_bands']}")
    print(f"[etl] salvo: {out}")
    return df


def load_dataset(cfg: dict) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(cfg["paths"]["dataset"])
    meta = json.loads(Path(cfg["paths"]["meta"]).read_text())
    return df, meta
