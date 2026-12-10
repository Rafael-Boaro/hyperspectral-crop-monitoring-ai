"""Treino do baseline LightGBM com validação cruzada espacial (GroupKFold por blocos)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

from src.data.etl import META_COLS, load_dataset
from src.data.splits import add_block_id, spatial_group_kfold
from src.models.predict_map import generate_map
from src.training.metrics import compute_metrics, format_metrics


def make_classifier(cfg: dict) -> LGBMClassifier:
    params = dict(cfg.get("lightgbm", {}))
    return LGBMClassifier(class_weight="balanced", n_jobs=-1, random_state=42, **params)


def run_training(cfg: dict, make_map: bool = True) -> dict:
    df, meta = load_dataset(cfg)
    n_classes = meta["n_classes"]
    feature_cols = [c for c in df.columns if c not in META_COLS]
    df = add_block_id(df, cfg["split"]["block_size"])
    X = df[feature_cols].to_numpy(dtype="float32")
    y = df["classe"].to_numpy()
    print(f"[train] {len(df)} amostras | {len(feature_cols)} features | {n_classes} classes | "
          f"{df['block_id'].nunique()} blocos de {cfg['split']['block_size']}x{cfg['split']['block_size']}")

    oof = np.full(len(df), -1, dtype="int32")
    fold_metrics = []
    for k, (tr, va) in enumerate(spatial_group_kfold(df, cfg["split"]["n_splits"], cfg["split"]["block_size"]), 1):
        clf = make_classifier(cfg).fit(X[tr], y[tr])
        oof[va] = clf.predict(X[va])
        m = compute_metrics(y[va], oof[va], n_classes)
        fold_metrics.append(m)
        missing = n_classes - len(clf.classes_)
        note = f" (AVISO: {missing} classe(s) ausente(s) no treino do fold)" if missing else ""
        print(f"[train] fold {k}: treino={len(tr)} val={len(va)} | {format_metrics(m)}{note}")

    mean = {key: float(np.mean([m[key] for m in fold_metrics])) for key in fold_metrics[0]}
    std = {key: float(np.std([m[key] for m in fold_metrics])) for key in fold_metrics[0]}
    pooled = compute_metrics(y, oof, n_classes)
    print(f"[train] média dos folds : {format_metrics(mean)}")
    print(f"[train] OOF agregado    : {format_metrics(pooled)}")

    # Modelo final: todos os dados rotulados.
    final = make_classifier(cfg).fit(X, y)
    model_path = Path(cfg["paths"]["model"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(model_path))
    print(f"[train] modelo salvo: {model_path}")

    result = {"folds": fold_metrics, "mean": mean, "std": std, "oof_pooled": pooled}
    Path(cfg["paths"]["metrics_json"]).write_text(json.dumps(result, indent=2))

    if make_map:
        generate_map(cfg, df, meta, oof, metrics_text=f"CV espacial (média dos folds): {format_metrics(mean)}")
    return result
