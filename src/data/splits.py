"""Divisão espacial em blocos (tiles) + GroupKFold, para evitar vazamento espacial."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def add_block_id(df: pd.DataFrame, block_size: int) -> pd.DataFrame:
    """Divide a grade (linha, coluna) em tiles block_size x block_size e cria `block_id`."""
    n_block_cols = int(df["coluna"].max()) // block_size + 1
    df = df.copy()
    df["block_id"] = (df["linha"] // block_size) * n_block_cols + (df["coluna"] // block_size)
    return df


def spatial_group_kfold(df: pd.DataFrame, n_splits: int, block_size: int):
    """Gera (train_idx, val_idx) posicionais; todos os pixels de um bloco ficam no mesmo fold."""
    df = df if "block_id" in df.columns else add_block_id(df, block_size)
    groups = df["block_id"].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(
            f"Só há {n_groups} blocos espaciais para {n_splits} folds. Reduza split.block_size ou n_splits."
        )
    gkf = GroupKFold(n_splits=n_splits)
    yield from gkf.split(df, df["classe"], groups)
