"""Divisão espacial em blocos (tiles) + StratifiedGroupKFold, para evitar vazamento espacial."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def add_block_id(df: pd.DataFrame, block_size: int) -> pd.DataFrame:
    """Divide a grade (linha, coluna) em tiles block_size x block_size e cria `block_id`."""
    n_block_cols = int(df["coluna"].max()) // block_size + 1
    df = df.copy()
    df["block_id"] = (df["linha"] // block_size) * n_block_cols + (df["coluna"] // block_size)
    return df


def spatial_group_kfold(df: pd.DataFrame, n_splits: int, block_size: int, seed: int = 42):
    """Gera (train_idx, val_idx) posicionais com StratifiedGroupKFold.

    Todos os pixels de um bloco ficam no mesmo fold (sem vazamento espacial) e o
    algoritmo tenta equilibrar a proporção de cada classe entre os folds, o que
    ajuda classes raras a aparecerem no treino e na validação.
    """
    df = df if "block_id" in df.columns else add_block_id(df, block_size)
    groups = df["block_id"].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(
            f"Só há {n_groups} blocos espaciais para {n_splits} folds. Reduza split.block_size ou n_splits."
        )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from sgkf.split(df, df["classe"], groups)
