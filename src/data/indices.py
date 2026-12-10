"""Índices espectrais: seleção da banda mais próxima de um comprimento de onda + spyndex."""
from __future__ import annotations

import numpy as np
import spyndex

# Nome usado no YAML -> nome do índice no spyndex (NDRE é catalogado como "NDREI").
SPYNDEX_ALIASES = {"NDRE": "NDREI"}

# Parâmetros (nomes spyndex) de cada índice -> chave de `target_bands_nm` no YAML.
BAND_PARAM_MAP = {"R": "red", "G": "green", "N": "nir", "RE1": "rededge"}


def band_nearest(wavelengths, target_nm: float) -> int:
    """Índice da banda cujo comprimento de onda é o mais próximo de `target_nm`."""
    wl = np.asarray(wavelengths, dtype="float64")
    return int(np.argmin(np.abs(wl - float(target_nm))))


def resolve_wavelengths(cfg_wl: dict, n_bands: int) -> np.ndarray:
    """Constrói o vetor de comprimentos de onda (nm) com `n_bands` elementos a partir do YAML."""
    mode = cfg_wl.get("mode", "list")
    if mode == "list":
        wl = np.asarray(cfg_wl["values_nm"], dtype="float64")
    elif mode == "linspace":
        wl = np.linspace(cfg_wl["start_nm"], cfg_wl["stop_nm"], int(cfg_wl["n_original"]))
        removed = np.asarray(cfg_wl.get("removed_bands_1based", []), dtype=int) - 1
        if removed.size:
            wl = np.delete(wl, removed)
    else:
        raise ValueError(f"wavelengths.mode inválido: {mode!r}")
    if wl.size != n_bands:
        raise ValueError(
            f"Nº de comprimentos de onda ({wl.size}) difere do nº de bandas do cubo ({n_bands}). "
            "Confira a seção 'wavelengths' do YAML."
        )
    return wl


def compute_indices(cube: np.ndarray, wavelengths, cfg: dict) -> tuple[np.ndarray, list[str], dict]:
    """Calcula os índices de `cfg['indices']` sobre o cubo (H, W, B) via spyndex.

    Retorna (cubo_indices (H, W, K), nomes, info_bandas) — info_bandas documenta qual banda foi
    usada para cada alvo (índice, λ real em nm).
    """
    targets = cfg["target_bands_nm"]
    chosen = {}
    arrays = {}
    for param, key in BAND_PARAM_MAP.items():
        idx = band_nearest(wavelengths, targets[key])
        chosen[key] = {"band_index": idx, "wavelength_nm": float(wavelengths[idx]), "target_nm": targets[key]}
        arrays[param] = cube[:, :, idx]

    out, names = [], []
    for name in cfg["indices"]:
        sp_name = SPYNDEX_ALIASES.get(name.upper(), name.upper())
        index = spyndex.indices.get(sp_name)
        if index is None:
            raise ValueError(f"Índice '{name}' (spyndex: '{sp_name}') não existe no spyndex.")
        params = {b: arrays[b] for b in index.bands if b in arrays}
        if "L" in index.bands:
            params["L"] = cfg.get("savi_L", 0.5)
        missing = [b for b in index.bands if b not in params]
        if missing:
            raise ValueError(f"Índice {name} requer bandas não mapeadas: {missing}")
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.asarray(spyndex.computeIndex(sp_name, **params), dtype="float32")
        out.append(val)
        names.append(name.lower())
    return np.stack(out, axis=-1), names, chosen
