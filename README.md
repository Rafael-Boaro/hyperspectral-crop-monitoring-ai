# AI4SDGs Space AI Solution - Hyperspectral Crop Monitoring

Pipeline em Python (CPU) que transforma cubos hiperespectrais em classificação de cobertura agrícola, com validação espacial que evita resultados inflados por vazamento entre pixels vizinhos. Desenvolvido pela equipe Código R para a competição AI4SDGs 2026, Track 3.

**Equipe:** Código R (Team ID: AI4SDGs-122)  
**Trilha:** Track 3 - Hyperspectral Crop Monitoring  
**Papel:** Líder Técnico (Team Leader) e Engenheiro de Dados / Engenheiro de IA

## Apresentação e Documento do Projeto

A apresentação oficial da proposta submetida à competição **AI4SDGs 2026 (Track 3)** — *AgriSpectrum 3D: Edge-ready hyperspectral crop intelligence from orbit to farm* (Team Código R — Rafael Paolielo Boaro e Renan Azarias) — está disponível no repositório:

- **Documento completo em PDF (12 slides):** [docs/AgriSpectrum_3D_STAR-VISION_2026_AI4SDGs.pdf](docs/AgriSpectrum_3D_STAR-VISION_2026_AI4SDGs.pdf)

> **Escopo entre documento e código:** o PDF apresenta a visão completa da solução proposta pela equipe (incluindo arquitetura alvo com 3D-CNN para inferência orbital/edge). Este repositório implementa e valida o **pipeline baseline supervisionado em CPU (ETL + PCA + LightGBM com validação espacial)**; a 3D-CNN ainda não faz parte do código atual.

<details>
<summary>Ver os slides da apresentação (12 slides)</summary>

<table>
<tr>
<td align="center"><img src="docs/slides/slide-01.png" width="320" alt="Slide 1: AgriSpectrum 3D"><br><sub>Slide 1: AgriSpectrum 3D — Team Código R</sub></td>
<td align="center"><img src="docs/slides/slide-02.png" width="320" alt="Slide 2: The Invisible Window — 14 Days"><br><sub>Slide 2: The Invisible Window (14 dias)</sub></td>
<td align="center"><img src="docs/slides/slide-03.png" width="320" alt="Slide 3: Why Farmers Act Too Late"><br><sub>Slide 3: Why Farmers Act Too Late</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/slides/slide-04.png" width="320" alt="Slide 4: From Raw Imagery to Decisions"><br><sub>Slide 4: From Raw Imagery to Decisions</sub></td>
<td align="center"><img src="docs/slides/slide-05.png" width="320" alt="Slide 5: Orbital Data Meets Lightweight 3D AI"><br><sub>Slide 5: Orbital Data Meets Lightweight 3D AI</sub></td>
<td align="center"><img src="docs/slides/slide-06.png" width="320" alt="Slide 6: End-to-End Orbital Pipeline"><br><sub>Slide 6: End-to-End Orbital Pipeline</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/slides/slide-07.png" width="320" alt="Slide 7: Why Hyperspectral Wins Early"><br><sub>Slide 7: Why Hyperspectral Wins Early (200+ bandas)</sub></td>
<td align="center"><img src="docs/slides/slide-08.png" width="320" alt="Slide 8: Early Signals Detected"><br><sub>Slide 8: Early Signals Detected</sub></td>
<td align="center"><img src="docs/slides/slide-09.png" width="320" alt="Slide 9: Who Benefits Directly"><br><sub>Slide 9: Who Benefits Directly</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/slides/slide-10.png" width="320" alt="Slide 10: Aligned With Global SDGs"><br><sub>Slide 10: Aligned With Global SDGs (ODS 2, 12 e 13)</sub></td>
<td align="center"><img src="docs/slides/slide-11.png" width="320" alt="Slide 11: Built for Real Fields"><br><sub>Slide 11: Built for Real Fields — Team Código R</sub></td>
<td align="center"><img src="docs/slides/slide-12.png" width="320" alt="Slide 12: Let's Build Space AI Together"><br><sub>Slide 12: Let's Build Space AI Together</sub></td>
</tr>
</table>

</details>

## Contexto e Problema

A competição AI4SDGs 2026, promovida pela Agência Espacial Brasileira (AEB), STAR.VISION e Orbital Space Environment (OSE), propõe o monitoramento agrícola de precisão com imagens hiperespectrais, alinhado aos Objetivos de Desenvolvimento Sustentável da ONU. Sensores hiperespectrais capturam centenas de bandas estreitas e contíguas, o que gera cubos de dados `(altura, largura, bandas)` com desafios específicos:

- **Redundância espectral:** bandas vizinhas são altamente correlacionadas, e é preciso reduzir dimensionalidade sem perder assinaturas sutis.
- **Autocorrelação espacial:** pixels vizinhos são quase idênticos, então uma validação com divisão aleatória mistura treino e teste e superestima a qualidade do modelo.
- **Parâmetros do sensor ainda indisponíveis:** os comprimentos de onda e a escala dos GeoTIFFs oficiais OSE-HS01/HS02 não constam no material disponível, e o código precisa funcionar antes de recebê-los.

## Solução Proposta

Como os GeoTIFFs oficiais ainda não foram usados, o fluxo foi construído e validado com o dataset público **Indian Pines** (AVIRIS, 200 bandas, 16 classes). A troca para os dados da OSE é feita apenas editando o YAML do sensor em `configs/`, sem alterar o código.

```text
cubo (H, W, B)
  -> limpeza (NaN, infinitos, negativos) e escala de reflectância
  -> normalização L2 por pixel
  -> índices espectrais (NDVI, NDWI, NDRE, SAVI) e PCA não supervisionada
  -> média e desvio padrão em janelas 3x3 e 5x5
  -> tabela pixel x features em Parquet (245 features)
  -> blocos espaciais 16x16 + StratifiedGroupKFold
  -> LightGBM -> métricas (OA, AA, Macro-F1, Kappa) + mapa 2D + importância das features
```

## Problemas Resolvidos e Desafios Técnicos

| Problema ou Desafio | Solução Adotada | Resultado / Benefício |
|---|---|---|
| Vazamento espacial inflando as métricas | Pixels agrupados em blocos (`block_id`); cada bloco fica inteiro no treino ou na validação | Métricas mais conservadoras e honestas |
| Classes raras ausentes do treino em alguns folds | `StratifiedGroupKFold` sobre os blocos, com blocos menores (16x16, 68 blocos) | Folds mais equilibrados; o log ainda avisa quando uma classe fica ausente |
| Efeito de brilho e iluminação nos espectros | Normalização L2 por pixel antes das demais features | Modelo recebe a forma da assinatura espectral |
| Alta dimensionalidade e pouca informação de contexto espacial | PCA (5 componentes) e estatísticas de janela (média e desvio) sobre índices e componentes | 245 features e ganho nas métricas |
| Dados oficiais com parâmetros desconhecidos | Sensor descrito em YAML (comprimentos de onda, escala, alvos de banda, caminhos) | Troca de sensor sem editar o código Python |
| Nomenclatura divergente da biblioteca de índices (NDRE vira `NDREI` em `spyndex`) | Alias aplicado automaticamente no código | Índice calculado sem intervenção manual |

## Funcionalidades

- Leitura de cubos `.mat` e GeoTIFF multibanda, com download automático configurável por YAML.
- ETL com limpeza, índices espectrais, PCA e estatísticas de janela, salvo em Parquet.
- Validação cruzada espacial com métricas OA, AA, Macro-F1 e Kappa por fold, média e desvio padrão.
- Modelo final em LightGBM com `class_weight='balanced'`, salvo em `models/`.
- Mapa PNG com três painéis: verdade-terreno, predição out-of-fold e predição da cena inteira.
- Exportação das 30 features mais importantes em CSV.
- Orquestrador por estágios: `download`, `etl` e `train`.

## Arquitetura e Tecnologias

| Camada | Tecnologia | Papel na Solução |
|---|---|---|
| Linguagem | Python 3 (ambiente testado com 3.12) | Pipeline modular em `src/` |
| Dados e tensores | NumPy, SciPy, pandas, PyArrow | Cubos `(H, W, B)`, filtros de janela, tabela pixel x feature e armazenamento em Parquet |
| Geoespacial | rasterio, rioxarray | Leitura de GeoTIFF multibanda e metadados geográficos |
| Índices espectrais | spyndex | Catálogo de índices (NDVI, NDWI, NDRE, SAVI) aplicado a arrays |
| Modelagem | LightGBM, scikit-learn | Classificador gradient boosting, PCA, `StratifiedGroupKFold` e métricas |
| Configuração | PyYAML | Descrição de sensor, janelas, split e hiperparâmetros por arquivo |
| Download | requests | Download automatizado dos datasets configurados em YAML |
| Visualização | Matplotlib | Mapa temático predito |

Dependências presentes em `requirements.txt` e ainda sem uso no pipeline atual: `spectral` e `optuna` (busca de hiperparâmetros, ainda não integrada).

## Decisões Técnicas e Trade-offs

- **LightGBM em CPU em vez de rede neural.** O pitch da equipe ([docs/AgriSpectrum_3D_STAR-VISION_2026_AI4SDGs.pdf](docs/AgriSpectrum_3D_STAR-VISION_2026_AI4SDGs.pdf)) descreve uma abordagem final com 3D-CNN. Este repositório contém o baseline supervisionado, que roda sem GPU e valida o fluxo de ponta a ponta. A 3D-CNN não está implementada aqui.
- **Validação por blocos em vez de split aleatório.** Resulta em números menores, porém realistas, dada a autocorrelação espacial.
- **PCA ajustada na cena inteira, sem usar rótulos.** Simplifica o fluxo, mas a transformação enxerga também pixels que depois caem na validação.
- **Configuração por YAML.** Cada sensor tem seu arquivo, com saídas separadas para não sobrescrever os resultados do Indian Pines.

## Segurança e Qualidade

- `.gitignore` exclui ambientes virtuais, dados brutos e processados, modelos, logs e arquivos de segredo; apenas `mapa_predito.png`, `metricas_cv.json` e `feature_importance.csv` ficam versionados em `outputs/`.
- O pipeline não usa credenciais nem variáveis de ambiente.
- Validação explícita: o ETL aborta com erro se o número de comprimentos de onda não coincidir com o número de bandas, e a validação cruzada falha se houver menos blocos que folds.
- Não há testes automatizados.

## Instalação e Execução

```bash
git clone https://github.com/Rafael-Boaro/hyperspectral-crop-monitoring-ai.git
cd hyperspectral-crop-monitoring-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

No Windows (PowerShell), ative o ambiente com `.\venv\Scripts\Activate.ps1`; os demais comandos são os mesmos.

Estágios individuais e outros sensores:

```bash
python run_pipeline.py --stage download
python run_pipeline.py --stage etl
python run_pipeline.py --stage train
python run_pipeline.py --stage train --no-map
python run_pipeline.py --config configs/ose_hs01.yaml
```

O guia detalhado, incluindo como usar os GeoTIFFs oficiais, está em [SETUP_E_GUIA.md](SETUP_E_GUIA.md). Se a instalação do `rasterio` falhar por falta de wheel, instale `gdal-bin` e `libgdal-dev` pelo gerenciador de pacotes do sistema.

## Configuração

O projeto não usa variáveis de ambiente. Toda a configuração fica em `configs/*.yaml`:

| Arquivo | Descrição |
|---|---|
| `configs/indian_pines.yaml` | Sensor de teste (Indian Pines), com download automático dos dados |
| `configs/ose_hs01.yaml`, `configs/ose_hs02.yaml` | Templates para os GeoTIFFs oficiais; comprimentos de onda, escala e nomes de arquivo estão marcados como `TODO` |

## Resultados e Limitações Conhecidas

- **Resultados verificados (Indian Pines, validação espacial com 5 folds, média):** OA 0,824, AA 0,797, Macro-F1 0,790 e Kappa 0,798, com 245 features e 68 blocos de 16x16. O pipeline completo rodou em 42,5 s em CPU. Valores por fold em [outputs/metricas_cv.json](outputs/metricas_cv.json), top 30 features em [outputs/feature_importance.csv](outputs/feature_importance.csv) e mapa temático abaixo ([outputs/mapa_predito.png](outputs/mapa_predito.png)):

![Mapa temático predito no Indian Pines](outputs/mapa_predito.png)
- **Comparação com o baseline anterior:** a primeira versão (bandas e índices com média 3x3, blocos 32x32, `GroupKFold`) obteve OA 0,597 e Macro-F1 0,502. As features, o tamanho de bloco e o particionador mudaram juntos, então a diferença não isola o efeito de cada mudança.
- **Limitações conhecidas:**
  - O código só foi executado com o Indian Pines; os GeoTIFFs oficiais OSE-HS01/HS02 ainda não foram processados.
  - Com poucos blocos, algumas classes raras ainda ficam ausentes do treino em certos folds (ocorreu no fold 2).
  - O painel de predição da cena inteira usa pixels vistos no treino e serve apenas para visualização.
  - A abordagem 3D-CNN do pitch não faz parte deste repositório.
  - Cenas de treino e teste separadas ainda não são suportadas.
