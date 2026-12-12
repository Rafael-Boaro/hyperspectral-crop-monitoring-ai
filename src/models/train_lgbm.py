"""Treino do baseline LightGBM com validação cruzada espacial (GroupKFold por blocos)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.data.etl import META_COLS, load_dataset
from src.data.splits import add_block_id, spatial_group_kfold
from src.models.predict_map import generate_map
from src.training.metrics import compute_metrics, format_metrics


def make_classifier(cfg: dict) -> LGBMClassifier:
    params = dict(cfg.get("lightgbm", {}))
    return LGBMClassifier(class_weight="balanced", n_jobs=-1, random_state=42, **params)


def save_feature_importance(model: LGBMClassifier, feature_cols: list[str], out_path: str, top_n: int = 30) -> pd.DataFrame:
    """Salva as `top_n` features mais importantes (ganho total e nº de splits) em CSV."""
    gain = model.booster_.feature_importance(importance_type="gain")
    split = model.booster_.feature_importance(importance_type="split")
    imp = pd.DataFrame({"feature": feature_cols, "gain": gain, "splits": split})
    imp["gain_pct"] = 100.0 * imp["gain"] / imp["gain"].sum()
    imp = imp.sort_values("gain", ascending=False).head(top_n).reset_index(drop=True)
    imp.insert(0, "rank", imp.index + 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imp.to_csv(out_path, index=False, float_format="%.6f")
    print(f"[train] top {top_n} features salvas: {out_path}")
    return imp


def print_fold_table(fold_metrics: list[dict], mean: dict, std: dict) -> None:
    print("\n| Fold |     OA |     AA | MacroF1 |  Kappa |")
    print("|------|--------|--------|---------|--------|")
    for k, m in enumerate(fold_metrics, 1):
        print(f"| {k:<4} | {m['OA']:.4f} | {m['AA']:.4f} | {m['MacroF1']:.4f}  | {m['Kappa']:.4f} |")
    print(f"| Media| {mean['OA']:.4f} | {mean['AA']:.4f} | {mean['MacroF1']:.4f}  | {mean['Kappa']:.4f} |")
    print(f"| Std  | {std['OA']:.4f} | {std['AA']:.4f} | {std['MacroF1']:.4f}  | {std['Kappa']:.4f} |\n")


def print_baseline_comparison(mean: dict, ref: dict) -> None:
    print("Comparacao com a baseline (media dos folds):")
    print("| Metrica  | Baseline | Novo   | Delta   |")
    print("|----------|----------|--------|---------|")
    for key, label in (("OA", "OA"), ("MacroF1", "MacroF1")):
        if key in ref:
            print(f"| {label:<8} | {ref[key]:.3f}    | {mean[key]:.3f}  | {mean[key] - ref[key]:+.3f}  |")
    print()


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
    print_fold_table(fold_metrics, mean, std)
    ref = cfg.get("baseline_reference", {})
    if ref:
        print_baseline_comparison(mean, ref)

    # Modelo final: todos os dados rotulados.
    final = make_classifier(cfg).fit(X, y)
    model_path = Path(cfg["paths"]["model"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(model_path))
    print(f"[train] modelo salvo: {model_path}")

    imp = save_feature_importance(final, feature_cols, cfg["paths"]["feature_importance_csv"])
    print(imp.head(10).to_string(index=False))

    result = {"folds": fold_metrics, "mean": mean, "std": std, "oof_pooled": pooled,
              "baseline_reference": ref, "n_features": len(feature_cols)}
    Path(cfg["paths"]["metrics_json"]).write_text(json.dumps(result, indent=2))

    if make_map:
        generate_map(cfg, df, meta, oof, metrics_text=f"CV espacial (média dos folds): {format_metrics(mean)}")
    return result
