# Código R — STAR.VISION 2026 AI4SDGs · Track 3 (Hyperspectral Crop Monitoring)

Pipeline 100% CPU: **cubo hiperespectral → ETL (limpeza + normalização L2 + índices + PCA + estatísticas de janela) → LightGBM com CV espacial → mapa 2D**.
Testado com Indian Pines; pronto para trocar pelos GeoTIFFs oficiais OSE-HS01/HS02.

> Nota: o pitch da equipe está em `docs/AgriSpectrum_3D_STAR-VISION_2026_AI4SDGs.pdf`. Ele descreve a abordagem final com
> 3D-CNN; este repositório contém o baseline supervisionado com LightGBM em CPU. O PDF não traz parâmetros dos sensores OSE,
> então λ das bandas, escala e nomes de arquivo estão como **TODO** nos templates `configs/ose_hs0*.yaml`.

## 1. Ambiente (Linux Mint)

```bash
sudo apt install python3-venv python3-pip      # só se faltar (neste PC já estava instalado)
cd ~/starvision-track3-codigo-r
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verificação rápida: `python -c "import rasterio, lightgbm, spyndex; print('ok')"`.
Se o `pip install rasterio` falhar em outra máquina (sem wheel), instale `sudo apt install gdal-bin libgdal-dev`.

## 2. Bibliotecas

| Pacote | Para que serve aqui |
|---|---|
| `numpy` | Arrays/cubos `(H, W, B)`, `band_nearest`, operações vetorizadas |
| `pandas` | Tabela pixel × feature (`linha`, `coluna`, `classe`, bandas, índices) |
| `scipy` | `loadmat` (.mat) e `ndimage.uniform_filter` (média espacial 3x3) |
| `pyarrow` | Motor do formato Parquet (`dataset_pronto.parquet`) |
| `rasterio` | Leitura de GeoTIFF multibanda (`(B,H,W)` → `(H,W,B)`) e metadados geográficos |
| `rioxarray` | Raster georreferenciado em xarray (útil p/ reprojetar/recortar/exportar mapa como GeoTIFF; ainda não usado no baseline) |
| `spectral` | Utilidades hiperespectrais (leitura ENVI, PCA, SAM…); reserva para exploração |
| `spyndex` | Catálogo de índices espectrais (NDVI, NDWI, NDRE→`NDREI`, SAVI) aplicados direto em arrays |
| `lightgbm` | Classificador gradient boosting (CPU), modelo do baseline |
| `scikit-learn` | `StratifiedGroupKFold`, PCA, métricas (confusion matrix, F1, Kappa) |
| `optuna` | Busca de hiperparâmetros (ainda não ligada ao pipeline; próximo passo) |
| `pyyaml` | Leitura dos `configs/*.yaml` |
| `matplotlib` | Mapa PNG predito |
| `requests` | Download dos dados (`--stage download`) |

## 3. Estrutura

```
starvision-track3-codigo-r/
├── configs/
│   ├── indian_pines.yaml      # sensor de teste (funcional)
│   ├── ose_hs01.yaml          # TEMPLATE OSE-HS01 (preencher TODOs)
│   └── ose_hs02.yaml          # TEMPLATE OSE-HS02 (preencher TODOs)
├── data/raw/                  # dados originais (.mat, .tif)
├── data/processed/            # dataset_pronto.parquet + dataset_meta.json
├── models/                    # lgbm_baseline.txt
├── outputs/                   # mapa_predito.png, metricas_cv.json, logs
├── src/data/
│   ├── loaders.py             # load_mat, load_geotiff, load_cube, load_labels, download_file
│   ├── indices.py             # band_nearest, resolve_wavelengths, compute_indices (spyndex)
│   ├── etl.py                 # limpeza → L2 → índices + PCA → média/desvio em janelas → flatten → filtro classe>0 → parquet
│   └── splits.py              # block_id (tiles) + StratifiedGroupKFold
├── src/models/
│   ├── train_lgbm.py          # CV espacial, métricas, modelo final, chama o mapa
│   └── predict_map.py         # predição da cena inteira + reconstrução 2D + PNG
├── src/training/metrics.py    # OA, AA, Macro-F1, Kappa
├── run_pipeline.py            # CLI orquestrador
├── requirements.txt
└── SETUP_E_GUIA.md
```

### O que o ETL faz (ordem)
1. Lê cubo `(H,W,B)` e divide por `reflectance_scale`.
2. NaN/±inf → 0; valores negativos → 0.
3. Calcula NDVI, NDWI, NDRE, SAVI com `spyndex` (banda mais próxima de Red 670, Green 550, NIR 800, RedEdge 720 nm).
4. Normaliza cada espectro por L2, calcula PCA (não supervisionada) e concatena bandas, índices e componentes. Em seguida aplica média espacial 3x3 e estatísticas (média e desvio) em janelas 3x3 e 5x5 **ainda em 3D**. Resultado: 245 features no Indian Pines (200 bandas, 9 índices/componentes por pixel e 36 de janela).
5. Achata para 2D mantendo `linha`/`coluna`; remove `classe_original == 0`; `classe` vira `0..N-1`.
6. Salva `data/processed/dataset_pronto.parquet` e `dataset_meta.json` (shape, mapeamento de classes, bandas usadas).

### Validação espacial
Os pixels são agrupados em tiles `block_size × block_size` (`block_id`); o `StratifiedGroupKFold` mantém cada tile inteiro no treino **ou** na validação
e tenta equilibrar as classes entre os folds, evitando vazamento por autocorrelação espacial (as janelas fazem pixels vizinhos quase idênticos). Os números serão menores que num split aleatório — e mais honestos.

## 4. Uso diário

```bash
cd ~/starvision-track3-codigo-r && source venv/bin/activate

python run_pipeline.py                      # tudo: download + ETL + treino + mapa (Indian Pines)
python run_pipeline.py --stage download     # só baixar dados
python run_pipeline.py --stage etl          # só gerar o parquet
python run_pipeline.py --stage train        # CV + modelo + mapa (usa o parquet existente)
python run_pipeline.py --stage train --no-map
python run_pipeline.py --config configs/ose_hs01.yaml
```

Saídas: `data/processed/dataset_pronto.parquet`, `models/lgbm_baseline.txt`, `outputs/mapa_predito.png`, `outputs/metricas_cv.json`.

O mapa tem 3 painéis: verdade-terreno · predição *out-of-fold* da CV espacial (a honesta) · predição da cena inteira pelo modelo final
(os pixels rotulados aqui foram vistos no treino, então este painel é otimista; serve para visualização).

Afinar o LightGBM: edite a seção `lightgbm:` do YAML. `class_weight='balanced'`, `n_jobs=-1` e `random_state=42` ficam fixos em `train_lgbm.py::make_classifier`.

## 5. Quando saírem os GeoTIFFs oficiais OSE-HS01/HS02

Não é preciso mexer no código Python. Copie os arquivos para `data/raw/` e edite **apenas** o YAML do sensor
(`configs/ose_hs01.yaml` ou `ose_hs02.yaml`, já criados como template). Linhas a alterar:

| Chave no YAML | O que fazer |
|---|---|
| `input.format` | já é `geotiff` |
| `input.cube_path` | caminho real do GeoTIFF multibanda (ex.: `data/raw/OSE-HS01.tif`) |
| `input.gt_path` | GeoTIFF de **1 banda** com os rótulos (0 = sem rótulo). Se os rótulos vierem em shapefile/CSV, rasterize-os antes na mesma grade do cubo |
| `input.reflectance_scale` | `1.0` se já é reflectância 0–1; `10000.0` se vier ×10000 |
| `input.download` | `[]` ou liste `url`/`dest` se houver link de download |
| `wavelengths.mode: list` + `values_nm` | um λ (nm) por banda, na ordem do GeoTIFF (consta na documentação/metadados do produto). O tamanho tem que ser igual ao nº de bandas, senão o ETL aborta com erro explícito |
| `target_bands_nm` | ajustar red/green/nir/rededge ao alcance espectral do sensor (se o sensor não cobrir um alvo, `band_nearest` pega a mais próxima — confira o log `[etl] bandas dos índices`) |
| `split.block_size` / `n_splits` | ajustar à dimensão da cena (precisa haver ≥ `n_splits` blocos com dados) |
| `paths.*` | já separados por sensor para não sobrescrever o Indian Pines |

Depois: `python run_pipeline.py --config configs/ose_hs01.yaml`.

Se houver cenas de treino e teste separadas, o próximo passo é adicionar em `run_training` um treino em todas as cenas de treino e avaliação direta na cena de teste.

## 6. Limitações conhecidas
- `spyndex` chama o NDRE de **`NDREI`**; o código faz esse alias automaticamente.
- O `.mat` v7.3 (HDF5) requer `h5py` (não faz parte do requirements; `pip install h5py` se necessário). Os de Indian Pines são v5.
- Com poucos blocos, algum fold pode ficar sem uma classe rara no treino (o log avisa); a AA/F1 ignoram classes ausentes na validação do fold.
