"""Leitura de cubos hiperespectrais (.mat e GeoTIFF multibanda) sempre no formato (H, W, B)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import requests


def load_mat(path: str | Path, key: str) -> np.ndarray:
    """Lê uma variável de um .mat (v5 via scipy; v7.3/HDF5 via h5py se disponível).

    Retorna array 2D (H, W) ou 3D (H, W, B).
    """
    path = Path(path)
    try:
        from scipy.io import loadmat

        data = loadmat(str(path))
    except NotImplementedError:  # .mat v7.3 (HDF5)
        import h5py  # noqa: WPS433  (dependência opcional)

        with h5py.File(path, "r") as f:
            arr = np.array(f[key])
        return arr.T if arr.ndim == 3 else arr
    if key not in data:
        keys = [k for k in data if not k.startswith("__")]
        raise KeyError(f"Chave '{key}' não encontrada em {path.name}. Chaves disponíveis: {keys}")
    return np.asarray(data[key])


def load_geotiff(path: str | Path) -> tuple[np.ndarray, dict]:
    """Lê GeoTIFF multibanda via rasterio: (B, H, W) -> (H, W, B).

    Retorna (cubo, perfil_rasterio). Bandas nodata são convertidas em NaN.
    """
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read().astype("float32")  # (B, H, W)
        profile = src.profile.copy()
        nodata = src.nodata
        descriptions = list(src.descriptions)
    if nodata is not None:
        arr[arr == nodata] = np.nan
    profile["band_descriptions"] = descriptions
    return np.transpose(arr, (1, 2, 0)), profile


def load_cube(cfg_input: dict) -> np.ndarray:
    """Carrega o cubo conforme `input.format` do YAML. Retorna (H, W, B)."""
    fmt = cfg_input["format"]
    if fmt == "mat":
        cube = load_mat(cfg_input["cube_path"], cfg_input["cube_key"])
    elif fmt == "geotiff":
        cube, _ = load_geotiff(cfg_input["cube_path"])
    else:
        raise ValueError(f"input.format inválido: {fmt!r} (use 'mat' ou 'geotiff')")
    if cube.ndim != 3:
        raise ValueError(f"Cubo esperado com 3 dimensões (H, W, B); recebido shape={cube.shape}")
    return cube


def load_labels(cfg_input: dict) -> np.ndarray:
    """Carrega o mapa de rótulos (H, W) inteiro; 0 = sem rótulo."""
    fmt = cfg_input["format"]
    if fmt == "mat":
        gt = load_mat(cfg_input["gt_path"], cfg_input["gt_key"])
    else:
        gt, _ = load_geotiff(cfg_input["gt_path"])
        if gt.shape[2] != 1:
            raise ValueError(f"GeoTIFF de rótulos deve ter 1 banda; tem {gt.shape[2]}")
        gt = np.nan_to_num(gt[:, :, 0], nan=0.0)
    return np.squeeze(gt).astype("int64")


def download_file(url: str, dest: str | Path, overwrite: bool = False, chunk: int = 1 << 20) -> Path:
    """Baixa `url` para `dest` (streaming). Não baixa de novo se já existir."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        print(f"[download] já existe: {dest}")
        return dest
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for part in r.iter_content(chunk_size=chunk):
                f.write(part)
    return dest
