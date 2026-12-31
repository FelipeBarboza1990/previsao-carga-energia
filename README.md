# Previsão da carga de energia do Sudeste/Centro-Oeste

[![Testes](https://github.com/FelipeBarboza1990/previsao-carga-energia/actions/workflows/tests.yml/badge.svg)](https://github.com/FelipeBarboza1990/previsao-carga-energia/actions/workflows/tests.yml)

Projeto de séries temporais com dados abertos do ONS (Operador Nacional do Sistema Elétrico): baixa a carga de energia diária de 2018 a dez/2026, limpa a série, analisa tendência, sazonalidade, feriados e a queda da COVID, e compara modelos para prever os próximos 30 dias do subsistema Sudeste/Centro-Oeste, que inclui o estado do Rio de Janeiro.

**Problema.** A carga de energia muda com o dia da semana, a estação do ano, os feriados e choques como a pandemia. Quem planeja a operação, compra energia ou acompanha o setor precisa de uma estimativa para as próximas semanas, e precisa saber quanto ela erra. A pergunta deste projeto é: **dá para prever a carga do Sudeste com 30 dias de antecedência e errar menos do que regras simples, como "repetir a semana passada"?** Para responder com honestidade, os modelos são testados em 12 previsões feitas como se estivéssemos no passado (backtest com origem móvel), sempre com dados só até a data da previsão.

![Última janela do backtest e previsão dos próximos 30 dias](docs/06_previsao_30_dias.png)

## Stack

- Python 3.12: pandas (limpeza e séries), requests (download), matplotlib (gráficos)
- statsmodels: SARIMAX com sazonalidade semanal e variáveis exógenas
- scikit-learn: `HistGradientBoostingRegressor` (previsão pontual e intervalos por regressão quantílica)
- holidays: feriados nacionais e pontos facultativos do Brasil
- pytest para os testes; uv para o ambiente (com `requirements.txt` para quem usa pip)

## Fonte dos dados

| Dado | Origem | Link exato |
|---|---|---|
| Página do conjunto de dados (descrição, dicionário e todos os arquivos) | ONS, Portal de Dados Abertos, "Carga de Energia Diária" | https://dados.ons.org.br/dataset/carga-energia |
| Carga diária por subsistema, 2018 a 2026 (9 CSVs anuais, separador `;`) | ONS, bucket público na AWS | `https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_{ANO}.csv` (ex.: [2026](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_2026.csv)) |
| Feriados nacionais e pontos facultativos | pacote [`holidays`](https://pypi.org/project/holidays/) 0.111 (Brasil, categorias `public` e `optional`) | não usa rede |

Data da coleta: 28/12/2026. O arquivo de 2026 ia até 25/12/2026. São 13.124 linhas (4 subsistemas x 3.281 dias, de 01/01/2018 a 25/12/2026), com colunas `id_subsistema`, `nom_subsistema`, `din_instante` e `val_cargaenergiamwmed` (carga em MW médio no dia). Licença dos dados: CC-BY (ONS).

A série veio completa: nenhum dia faltando, nenhuma duplicata e nenhum valor zerado no período. Mesmo assim o tratamento existe e está testado, porque o ONS revisa os dados depois de publicados.

**Mudanças de metodologia (importante).** Segundo a própria página do ONS, a carga passou a incluir, a partir de mar/2021, a geração de usinas não despachadas pelo ONS e, a partir de 29/04/2023, a estimativa da micro e minigeração distribuída (MMGD, como painéis solares em telhados). Por isso parte do crescimento da série é mudança de conta, e não só aumento de consumo. Os modelos lidam com isso olhando o nível recente (SARIMAX com 2 anos de histórico; gradient boosting com valores relativos à média dos últimos 28 dias).

## Arquitetura

```mermaid
flowchart LR
    A[ONS<br>9 CSVs anuais<br>2018 a 2026] --> E[extract.py]
    E --> R[(data/raw)]
    R --> T[transform.py<br>tipos, duplicatas,<br>dias faltantes]
    T --> P[(data/processed<br>carga_diaria.csv)]
    P --> D[eda.py<br>tendência, sazonalidade,<br>feriados, COVID]
    P --> B[backtest.py<br>12 cortes x 30 dias]
    F[features.py<br>calendário e feriados] --> M
    M[modelos.py<br>2 baselines, SARIMAX,<br>gradient boosting] --> B
    D --> C[(reports/*.csv)]
    B --> C
    C --> G[graficos.py]
    G --> I[docs/*.png]
```

Limpeza (`src/transform.py`):

- data `"2026-12-25"` vira data; texto fora do formato gera erro em vez de virar vazio;
- carga vira número (aceita vírgula decimal); valor vazio, não numérico ou menor ou igual a zero é tratado como dia faltante;
- linhas repetidas com o mesmo valor ficam uma só; a mesma data com dois valores diferentes para o pipeline com erro;
- a série é reindexada para todos os dias do calendário; dias faltantes são preenchidos por interpolação linear e marcados na coluna `imputado`;
- `DATA_LIMITE` (em `src/config.py`) fixa o último dia usado (25/12/2026), para que os números deste README possam ser reproduzidos mesmo depois que o ONS publicar dias novos.

## Análise exploratória

Os números abaixo são do subsistema Sudeste/Centro-Oeste, em MW médio (MWmed). Tabelas completas em `reports/eda_*.csv`.

**Tendência.** A carga média foi de 36.486 MWmed em 2018 para 44.226 MWmed em 2025 (+21,2%) e 44.919 MWmed em 2026 (até 25/12). O recorde diário da série é de 55.585 MWmed em 18/02/2025; o segundo maior valor é recente, 55.380 MWmed em 23/12/2026. Lembrando: parte da alta vem das mudanças de metodologia de 2021 e 2023.

![Carga diária do Sudeste/Centro-Oeste, 2018 a 2026](docs/01_carga_diaria_sudeste.png)

**Sazonalidade semanal e anual.** Em relação à média da própria semana, o domingo fica 12,3% abaixo e o sábado 4,2% abaixo; de terça a quinta, de 4,0% a 4,4% acima. No ano (média de 2024 e 2025, os dois anos completos já com a metodologia atual), fevereiro fica 10,1% acima da média anual e julho 8,2% abaixo: o verão puxa a carga para cima.

![Sazonalidade por dia da semana e por mês](docs/02_sazonalidade_semana_ano.png)

**Feriados.** Comparando cada feriado nacional que caiu em dia útil com o mesmo dia da semana uma semana antes e uma depois, a carga caiu em média 11,6% (49 ocorrências de 2018 a 2026). A maior queda é na Sexta-feira Santa (-15,9%, 9 ocorrências); a menor, na Consciência Negra, feriado nacional desde 2024 (-5,0%, 3 ocorrências). Natal e Ano-Novo ficam fora dessa conta porque as semanas vizinhas também são atípicas.

**COVID-2020.** A carga de abril/2020 ficou 14,5% abaixo de abril/2019, e a de maio, 12,6% abaixo. Na média móvel de 28 dias, o pior momento foi -14,8% (05/05/2020). Em julho/2020 a carga já estava no nível de 2019 (+0,2%), e o ano de 2020 terminou 2,3% abaixo de 2019.

![Feriados e COVID-2020](docs/03_feriados_covid.png)

**Outros subsistemas.** De 2018 a 2025, a carga média cresceu 57% no Norte, 28% no Nordeste, 24% no Sul e 21% no Sudeste/Centro-Oeste, que continua sendo de longe o maior (44.226 MWmed em 2025, contra 13.804 do Sul).

![Crescimento por subsistema](docs/04_crescimento_subsistemas.png)

## Previsão de 30 dias

### Modelos

| Modelo | Como prevê |
|---|---|
| Ingênuo sazonal (semana anterior) | repete a última semana conhecida: cada dia recebe a carga do mesmo dia da semana mais recente |
| Média móvel de 4 semanas | média das 4 últimas ocorrências do mesmo dia da semana |
| SARIMAX(1,0,1)(0,1,1)[7] | modelo estatístico no log da carga, com sazonalidade semanal, sazonalidade anual (termos de Fourier) e feriados, Carnaval, pontos facultativos, pontes e fim de ano como variáveis exógenas; treinado nos 2 anos anteriores a cada corte |
| Gradient boosting | `HistGradientBoostingRegressor` com previsão direta dos 30 dias: horizonte, calendário e feriados do dia-alvo, e defasagens que só usam dias até a data da previsão (semana anterior, média de 4 semanas, mesmo dia 364 dias antes), tudo relativo ao nível dos últimos 28 dias |

Feriados (`src/features.py`): feriados nacionais do pacote `holidays`, Carnaval (segunda e terça), Quarta-feira de Cinzas e Corpus Christi, vésperas de Natal e Ano-Novo, pontes (segunda antes de feriado na terça, sexta depois de feriado na quinta) e 26 a 30 de dezembro.

### Backtest com origem móvel

12 cortes, um a cada 30 dias, de 30/12/2025 a 25/11/2026. Em cada corte, cada modelo recebe só a carga até aquele dia e prevê os 30 dias seguintes. As 12 janelas cobrem 360 dias seguidos (31/12/2025 a 25/12/2026). MAPE = erro percentual absoluto médio; MAE = erro absoluto médio em MW médio; cobertura = % dos dias em que o valor real caiu dentro do intervalo de 80%.

| Modelo | MAPE | MAE (MWmed) | Cobertura do intervalo de 80% | MAPE menor que o ingênuo em |
|---|---:|---:|---:|---:|
| **SARIMAX** | **3,92%** | **1.793** | 78,3% | 20,2% |
| Gradient boosting | 4,06% | 1.835 | 66,9% | 17,3% |
| Média móvel de 4 semanas | 4,79% | 2.149 | sem intervalo | 2,3% |
| Ingênuo sazonal (semana anterior) | 4,91% | 2.197 | sem intervalo | - |

![MAPE do backtest por modelo e por janela](docs/05_backtest_mape.png)

**Quem ganhou e por quanto.** O SARIMAX teve o menor erro: MAPE de 3,92% contra 4,91% do ingênuo sazonal (erro 20% menor, cerca de 400 MWmed a menos por dia) e 4,79% da média móvel. Foi o melhor modelo em 8 das 12 janelas e superou o ingênuo em 10 das 12. O gradient boosting ficou perto (4,06%), então a diferença entre os dois modelos é pequena; os dois ficaram claramente à frente dos baselines.

Outros pontos do resultado (`reports/backtest_*.csv`):

- Nos 7 primeiros dias o SARIMAX erra 3,2%; do dia 8 ao 30, entre 4,0% e 4,3%. O ingênuo erra entre 4,4% e 5,1% em todas as faixas.
- Em metade dos dias o erro do SARIMAX ficou abaixo de 3,2%, e em 68% dos dias abaixo de 5%.
- O intervalo de 80% do SARIMAX acertou 78,3% dos dias, perto do prometido; o do gradient boosting só 66,9%, ou seja, estreito demais.
- As duas piores janelas do SARIMAX foram as últimas (27/10 a 25/11 e 26/11 a 25/12/2026, MAPE perto de 7%): a carga subiu muito acima do padrão no fim de novembro e em dezembro, com o segundo maior valor da série em 23/12. O maior erro de um dia foi no Natal de 2026: previu 45.050 e o real foi 36.478 MWmed (o modelo usa um único efeito para todos os feriados, e o Natal derruba a carga mais que a média).

**Escolha do SARIMAX sem olhar o teste.** A especificação foi escolhida antes, em outras 12 janelas (05/01/2025 a 30/12/2025), com `src/selecao_sarimax.py`: SARIMAX(1,0,1)(0,1,1)[7] com 2 anos de histórico teve MAPE de 3,70%, contra 3,76% com 3 anos e 5,76% do SARIMAX(1,1,1)(1,0,1)[7]. Nessas mesmas janelas de 2025, o gradient boosting teve 4,34% e o ingênuo, 6,03%. O gradient boosting não teve ajuste de hiperparâmetros.

### Próximos 30 dias

A previsão do SARIMAX para 26/12/2026 a 24/01/2027 está em `reports/previsao_30_dias.csv` (com os outros modelos para comparação) e no gráfico do topo. A média prevista é de 46.227 MWmed, com intervalo de 80% de cerca de ±6,5% em torno de cada dia; de 04/01 a 24/01/2027, a média prevista é de 47.572 MWmed. No mesmo período do ano anterior (26/12/2025 a 24/01/2026), a carga real média foi de 46.105 MWmed.

**Resposta à pergunta:** dá para prever a carga do Sudeste com 30 dias de antecedência com erro médio perto de 4%, e um modelo com sazonalidade e feriados erra 20% menos que repetir a semana passada. Mas o erro não é uniforme: em semanas de carga fora do padrão (como dezembro de 2026) e em feriados grandes como o Natal, o erro passa de 7% na janela e de 20% no dia.

## Como executar

Pré-requisito: Python 3.12.

```bash
git clone https://github.com/FelipeBarboza1990/previsao-carga-energia.git
cd previsao-carga-energia
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# pipeline completo: baixa os 9 CSVs (cerca de 500 KB), limpa, analisa, roda o backtest e gera os gráficos
python -m src.pipeline

# ou etapa por etapa
python -m src.extract
python -m src.transform
python -m src.eda
python -m src.backtest
python -m src.graficos

# escolha da especificação do SARIMAX em janelas de 2025 (opcional, alguns minutos)
python -m src.selecao_sarimax

# testes
pytest
```

O pipeline completo leva cerca de 4 minutos, quase tudo no backtest (13 ajustes de SARIMAX e 39 de gradient boosting). O extract pula os anos que já estão em `data/raw/`; `python -m src.pipeline --sem-download` refaz tudo sem internet. Para usar dados mais novos: mude `DATA_LIMITE` em `src/config.py` (ou deixe `None`) e rode `python -m src.pipeline --atualizar`, que baixa de novo o arquivo do ano corrente. Quem usa [uv](https://docs.astral.sh/uv/) pode rodar `uv sync` e trocar `python` por `uv run python` (o `pyproject.toml` tem as mesmas versões do `requirements.txt`).

## Estrutura

```
previsao-carga-energia/
├── data/
│   ├── raw/                  # CSVs do ONS, fora do Git
│   └── processed/            # carga_diaria.csv, fora do Git (gerado pelo transform)
├── docs/                     # gráficos PNG gerados por src/graficos.py
├── reports/                  # tabelas da EDA, do backtest e da previsão
├── src/
│   ├── config.py             # caminhos, anos, subsistemas, horizonte, cortes, SARIMAX
│   ├── extract.py            # download dos CSVs anuais
│   ├── transform.py          # tipos, duplicatas, dias faltantes
│   ├── features.py           # calendário, feriados e base do gradient boosting
│   ├── eda.py                # tendência, sazonalidade, feriados, COVID
│   ├── metricas.py           # MAE, MAPE, cobertura do intervalo
│   ├── modelos.py            # baselines, SARIMAX, gradient boosting
│   ├── backtest.py           # cortes, divisão treino/teste, backtest e previsão futura
│   ├── selecao_sarimax.py    # escolha do SARIMAX em janelas de 2025
│   ├── graficos.py           # gera os PNG de docs/
│   └── pipeline.py           # roda tudo em ordem
└── tests/                    # pytest, sem rede
```

## Testes

`pytest` roda 27 testes, sem acesso à rede:

- `tests/test_transform.py`: leitura do CSV com BOM e `;`, erro quando falta coluna, vírgula decimal, zero e texto virando dia faltante, data fora do formato, duplicata idêntica removida e duplicata com valores diferentes gerando erro, interpolação de dias faltantes com a marca `imputado`, valor válido preferido a um vazio na mesma data.
- `tests/test_features.py`: feriado, Carnaval, Quarta-feira de Cinzas, véspera, fim de ano e pontes em datas conhecidas; **sem vazamento de dados**: as variáveis de uma data de previsão não mudam quando os dias seguintes são apagados ou alterados; as defasagens apontam para o dia certo (mesmo dia da semana, só do passado).
- `tests/test_metricas.py`: MAE e MAPE com valores calculados à mão, rejeição de zero, NaN e tamanhos diferentes, cobertura do intervalo.
- `tests/test_backtest.py`: datas de corte, treino e teste sem sobreposição, o modelo só recebe dados até o corte, ordenação e ganho na tabela de métricas, baselines repetindo o padrão semanal e o gradient boosting aprendendo uma série sintética.

## Limitações

- **Sem temperatura.** A carga depende muito do calor (ar-condicionado), e nenhum modelo aqui usa previsão do tempo. Isso explica parte dos erros grandes em semanas atípicas, como dezembro de 2026; incluir temperatura é o próximo passo natural.
- **Mudanças de metodologia do ONS** (2021 e 2023) quebram a comparação direta entre anos e afetam o crescimento calculado.
- **Um efeito para todos os feriados no SARIMAX.** O Natal, que derruba a carga mais que a média dos feriados, teve o maior erro do backtest.
- **Feriados só nacionais.** Feriados estaduais e municipais (como São Jorge no RJ ou o aniversário de São Paulo) não entram, e o subsistema mistura vários estados.
- **Um ano de teste.** O backtest cobre 360 dias de 2026; a diferença entre SARIMAX e gradient boosting (0,14 ponto percentual) é pequena demais para afirmar que um é melhor que o outro em qualquer ano.
- **Dados revisáveis.** O ONS avisa que os dados passam por consistência e podem mudar depois de publicados.

## Autor

**Felipe Barboza** · [LinkedIn](https://www.linkedin.com/in/felipe-barboza) · [GitHub](https://github.com/FelipeBarboza1990)

Licença MIT.
