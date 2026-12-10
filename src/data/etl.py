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


def build_feature_cube(cfg: dict) -> tuple[np.ndarray, list[str], dict]:
    """Cubo (H, W, B) -> cubo de features (H, W, B+K) limpo, com índices e média espacial 3x3.

    Tudo é feito com o cubo ainda 3D. Também usado por predict_map para prever a cena inteira.
    """
    cube = load_cube(cfg["input"])
    wavelengths = resolve_wavelengths(cfg["wavelengths"], cube.shape[2])
    cube = clean_cube(cube, cfg["input"].get("reflectance_scale", 1.0))

    idx_cube, idx_names, chosen = compute_indices(cube, wavelengths, cfg)
    idx_cube = np.nan_to_num(idx_cube, nan=0.0, posinf=0.0, neginf=0.0)
    full = np.concatenate([cube, idx_cube], axis=-1)
    full = spatial_mean(full, cfg["preprocess"].get("spatial_mean_window", 3))

    band_names = [f"b{i + 1:03d}_{wavelengths[i]:.0f}nm" for i in range(cube.shape[2])]
    info = {"wavelengths_nm": wavelengths.tolist(), "chosen_bands": chosen}
    return full.astype("float32"), band_names + idx_names, info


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
