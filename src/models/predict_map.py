"""Inferência com o modelo salvo e reconstrução do mapa 2D (H, W)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from matplotlib.colors import ListedColormap
from pathlib import Path

from src.data.etl import build_feature_cube


def to_grid(df: pd.DataFrame, values, shape_hw, fill=-1) -> np.ndarray:
    """Coloca `values` (um por linha de df) na grade (H, W) usando linha/coluna."""
    grid = np.full(shape_hw, fill, dtype="int32")
    grid[df["linha"].to_numpy(), df["coluna"].to_numpy()] = np.asarray(values)
    return grid


def predict_full_scene(cfg: dict, model_path: str, feature_names: list[str]) -> np.ndarray:
    """Prediz a cena inteira (inclusive pixels sem rótulo) -> grade (H, W) de classes 0..N-1."""
    booster = lgb.Booster(model_file=str(model_path))
    features, names, _ = build_feature_cube(cfg)
    if names != feature_names:
        raise ValueError("Features do cubo diferem das usadas no treino; rode o ETL de novo.")
    H, W, F = features.shape
    proba = booster.predict(features.reshape(-1, F))
    return np.argmax(proba, axis=1).reshape(H, W).astype("int32")


def plot_maps(gt_grid, oof_grid, full_grid, n_classes, out_path, title="", metrics_text="") -> Path:
    """Painel com: verdade-terreno | predição OOF (CV espacial) | predição da cena inteira."""
    base = plt.get_cmap("tab20")
    colors = [base(i % 20) for i in range(n_classes)]
    cmap = ListedColormap(colors)
    cmap.set_bad("white")

    panels = [
        ("Verdade-terreno", np.ma.masked_equal(gt_grid, -1)),
        ("Predição OOF (CV espacial por blocos)", np.ma.masked_equal(oof_grid, -1)),
        ("Predição da cena inteira (modelo final)", full_grid),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (name, grid) in zip(axes, panels):
        im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=n_classes - 1, interpolation="nearest")
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, ticks=range(n_classes))
    cbar.set_label("classe (0..N-1)")
    fig.suptitle(f"{title}\n{metrics_text}", fontsize=12)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_map(cfg: dict, df: pd.DataFrame, meta: dict, oof_pred, metrics_text: str = "") -> Path:
    shape = tuple(meta["shape_hw"])
    n_classes = meta["n_classes"]
    gt_grid = to_grid(df, df["classe"], shape)
    oof_grid = to_grid(df, oof_pred, shape)
    full_grid = predict_full_scene(cfg, cfg["paths"]["model"], meta["feature_names"])
    out = plot_maps(gt_grid, oof_grid, full_grid, n_classes, cfg["paths"]["map_png"],
                    title=f"Sensor: {cfg['sensor']}", metrics_text=metrics_text)
    print(f"[map] salvo: {out}")
    return out
