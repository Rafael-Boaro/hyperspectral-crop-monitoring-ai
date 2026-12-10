#!/usr/bin/env python
"""Orquestrador do pipeline STAR.VISION 2026 Track 3 (equipe Código R).

Exemplos:
    python run_pipeline.py                                  # download (se faltar) + ETL + treino + mapa
    python run_pipeline.py --stage etl
    python run_pipeline.py --stage train
    python run_pipeline.py --config configs/ose_hs01.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # caminhos do YAML são relativos à raiz do projeto
sys.path.insert(0, str(ROOT))

from src.data.etl import run_etl  # noqa: E402
from src.data.loaders import download_file  # noqa: E402
from src.models.train_lgbm import run_training  # noqa: E402

STAGES = ["download", "etl", "train", "all"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline hiperespectral: ETL -> LightGBM -> mapa")
    p.add_argument("--config", default="configs/indian_pines.yaml", help="YAML do sensor")
    p.add_argument("--stage", choices=STAGES, default="all",
                   help="download | etl | train (treino + mapa) | all (padrão)")
    p.add_argument("--no-map", action="store_true", help="não gerar o mapa PNG no treino")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"=== Sensor: {cfg['sensor']} | config: {args.config} | stage: {args.stage} ===")
    t0 = time.time()

    if args.stage in ("download", "all"):
        for item in cfg["input"].get("download") or []:
            download_file(item["url"], item["dest"])
    if args.stage in ("etl", "all"):
        run_etl(cfg)
    if args.stage in ("train", "all"):
        run_training(cfg, make_map=not args.no_map)

    print(f"=== Concluído em {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
