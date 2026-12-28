"""Configurações do projeto: caminhos, arquivos do ONS, subsistemas e parâmetros da previsão."""

import logging
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
DIR_PROCESSED = RAIZ / "data" / "processed"
DIR_REPORTS = RAIZ / "reports"
DIR_DOCS = RAIZ / "docs"
ARQ_CARGA_DIARIA = DIR_PROCESSED / "carga_diaria.csv"

# Fonte: ONS, conjunto "Carga de Energia Diária" (https://dados.ons.org.br/dataset/carga-energia).
# Um CSV por ano no bucket público do ONS na AWS; o do ano corrente é atualizado todo dia.
URL_CSV_ANO = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_{ano}.csv"
ANO_INICIAL = 2018
ANO_FINAL = 2026
# Último dia usado na análise. O arquivo do ano corrente ganha um dia novo todo
# dia; fixar a data mantém os números do README reproduzíveis. Para usar os dados
# mais recentes, troque a data (ou use None) e rode com --atualizar.
DATA_LIMITE: str | None = "2026-12-25"

# Colunas do CSV do ONS -> nomes usados no projeto.
COLUNAS_ONS = {
    "id_subsistema": "id_subsistema",
    "nom_subsistema": "subsistema",
    "din_instante": "data",
    "val_cargaenergiamwmed": "carga_mwmed",
}

# Subsistemas do SIN. O RJ fica no Sudeste/Centro-Oeste ("SE").
SUBSISTEMAS = {
    "SE": "Sudeste/Centro-Oeste",
    "S": "Sul",
    "NE": "Nordeste",
    "N": "Norte",
}
SUBSISTEMA_FOCO = "SE"

# Previsão: horizonte de 30 dias e backtest com 12 origens, uma a cada 30 dias,
# terminando no último dia com dado. As 12 janelas cobrem os últimos 360 dias.
HORIZONTE = 30
N_CORTES = 12
PASSO_CORTES = 30

# SARIMAX: especificação escolhida em janelas de 2025 (src/selecao_sarimax.py),
# antes do backtest de 2026. Usa só os últimos 2 anos antes de cada corte.
ORDEM_SARIMAX = (1, 0, 1)
ORDEM_SAZONAL_SARIMAX = (0, 1, 1, 7)
JANELA_SARIMAX_DIAS = 2 * 365

# Intervalo de previsão: 80% (quantis 10% e 90%).
QUANTIS_INTERVALO = (0.10, 0.90)

SEMENTE = 42


def configurar_log() -> None:
    """Configura o logging do pipeline (hora, nível e mensagem)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
