# AI4SDGs Space AI Solution - Hyperspectral Crop Monitoring

Arquitetura de dados espaciais e pipeline de visao computacional com dados de satelite hiperespectrais para monitoramento agricola de precisao, desenvolvido para a competicao global AI4SDGs.

**Equipe:** Codigo R (Team ID: AI4SDGs-122)  
**Trilha:** Track 3 - Hyperspectral Crop Monitoring  
**Papel:** Lider Tecnico (Team Leader) e Engenheiro de Dados / Engenheiro de IA  

---

## Visao geral

Este repositorio documenta a arquitetura de engenharia de dados e a solucao de inteligencia artificial desenvolvida pela equipe **Codigo R** para a competicao internacional **AI4SDGs 2026**, promovida em parceria pela Agencia Espacial Brasileira (AEB), STAR.VISION e Orbital Space Environment (OSE).

O objetivo do projeto e estruturar uma esteira escalavel de processamento e modelagem preditiva sobre imagens orbitais hiperespectrais cobrindo mais de **10.000 km² de lavouras reais**, viabilizando a deteccao precoce de anomalias na vegetacao, estresse hidrico e deficiencias nutricionais em conformidade com os Objetivos de Desenvolvimento Sustentavel (ODS/SDGs da ONU).

## O Desafio Tecnico (Engenharia de Dados Hiperespectrais)

Diferente de imagens multiespectrais convencionais (que capturam poucas bandas largas como Vermelho, Verde, Azul e Infravermelho Proximo), sensores hiperespectrais capturam centenas de bandas espectrais estreitas e contiguas ao longo do espectro eletromagnetico (VNIR e SWIR).

Esse formato gera cubos de dados multidimensionais (*Data Cubes*) de altissima densidade volumetrica, trazendo desafios criticos:
- **Redundancia espectral e correlacao entre bandas:** Necessidade de tecnicas de reducao de dimensionalidade sem perda de assinaturas biologicas sutis.
- **Data Quality e mitigacao de ruidos atmosfericos:** Remocao de bandas com alta absorcao de vapor d'agua e atenuacao de espalhamento de particulas.
- **Alinhamento e Ground Truth:** Registro espacial preciso entre as coordenadas do sensor orbital e os dados terrestres de colheita.

## Arquitetura do Pipeline Proposto

```
[ Sensor Hiperespectral OSE ]
              |
              v
[ Ingestao & Calibracao Radiometrica ] --> (Rasterio / GDAL)
              |
              v
[ Limpeza Espectral & QA ] -----------> (Mascara de nuvens, remocao de bandas ruidosas)
              |
              v
[ Feature Engineering ] --------------> (Indices biofisicos: NDVI, NDWI, PRI, SAVI)
              |
              v
[ Modelagem Preditiva ] --------------> (CNNs 3D / Modelos Espaciais-Espectrais em PyTorch)
              |
              v
[ Dashboard Analitico ] --------------> (Mapas de estresse hidrico e recomendacao de manejo)
```

## Baseline Implementado (LightGBM em CPU)

Alem da arquitetura proposta acima, o repositorio traz um baseline supervisionado que roda 100% em CPU e valida o fluxo de ponta a ponta com o dataset publico Indian Pines (AVIRIS, 200 bandas). Os GeoTIFFs oficiais OSE-HS01/HS02 entram apenas trocando o YAML do sensor em `configs/`.

```
cubo (H, W, B) --> limpeza (NaN/inf/negativos) --> NDVI, NDWI, NDRE, SAVI (spyndex)
  --> media espacial 3x3 --> tabela (linha, coluna, classe, features) em parquet
  --> blocos espaciais 32x32 + GroupKFold --> LightGBM --> metricas + mapa 2D
```

Decisao relevante: a validacao usa blocos geograficos inteiros por fold (`GroupKFold` sobre `block_id`), porque a media 3x3 e a autocorrelacao espacial tornam pixels vizinhos quase identicos e inflariam as metricas num split aleatorio.

Resultado verificado no Indian Pines (CV espacial, 5 folds, media): OA 0.597, AA 0.599, Macro-F1 0.502, Kappa 0.521. Mapa em `outputs/mapa_predito.png`. Limitacao conhecida: com apenas 22 blocos, algumas classes raras ficam fora do treino em certos folds.

Execucao rapida (detalhes em `SETUP_E_GUIA.md`):

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

## Tecnologias e Ferramentas

| Camada | Tecnologia | Finalidade |
|---|---|---|
| Linguagem | Python 3.10+ | Desenvolvimento central dos scripts de processamento |
| Processamento Geoespacial | GDAL, Rasterio | Manipulacao de GeoTIFFs e projecoes cartograficas |
| Tensores e Algebra Linear | NumPy, SciPy | Operacoes matriciais sobre cubos espectrais |
| Reducao de Dimensionalidade | Scikit-Learn (PCA, ICA) | Extracao de componentes principais espectrais |
| Inteligencia Artificial | PyTorch | Modelagem de redes neurais convolucionais (CNN 2D/3D) |
| Visualizacao Cartografica | Matplotlib, GeoPandas | Geracao de mapas tematicos e curvas espectrais |

## Estrutura do Repositorio

- `docs/`: Documentacao conceitual, resumos tecnicos e entregaveis submetidos para as fases da competicao.
- `src/`: Scripts Python modulares para leitura de metadados, processamento de bandas e pipeline de QA.
- `notebooks/`: Analise Exploratoria de Dados (EDA) e prototipagem de assinaturas espectrais de culturas.

## Ambiente e Execucao Local

Para preparar o ambiente de desenvolvimento local e executar as rotinas de processamento no Linux Mint:

```bash
# 1. Clonar o repositorio
git clone https://github.com/Rafael-Boaro/hyperspectral-crop-monitoring-ai.git
cd hyperspectral-crop-monitoring-ai

# 2. Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar as dependencias geoespaciais e tensores
pip install --upgrade pip
pip install numpy scipy rasterio scikit-learn torch matplotlib geopandas
```

## Atribuicoes de Lideranca Tecnica

- Coordenacao da equipe na definicao de escopo e estrategia de dados da solucao.
- Modelagem do fluxo de integracao e sanitizacao de tensores espaciais.
- Documentacao de conformidade com padroes de metadados OGC e integridade de dados cientificos.
