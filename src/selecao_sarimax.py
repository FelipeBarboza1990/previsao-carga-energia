"""Escolha da especificação do SARIMAX em janelas de 2025, antes do backtest de 2026.

Escolher o modelo olhando as mesmas janelas usadas para medir o erro deixaria o
resultado otimista. Por isso as candidatas são comparadas em 12 janelas de 30 dias
que terminam no dia anterior à primeira janela do backtest principal; a vencedora
vai para `src/config.py` e só então é avaliada nas janelas de 2026.

Demora alguns minutos (36 ajustes de SARIMAX) e não faz parte do pipeline:
    python -m src.selecao_sarimax
"""

import logging
from functools import partial

import pandas as pd

from src.backtest import gerar_cortes, rodar_backtest, tabela_metricas
from src.config import DIR_REPORTS, HORIZONTE, N_CORTES, PASSO_CORTES, SUBSISTEMA_FOCO, configurar_log
from src.modelos import BASELINES, MODELOS, sarimax
from src.transform import carregar_serie

logger = logging.getLogger(__name__)

CANDIDATAS = {
    "SARIMAX(1,1,1)(1,0,1)[7], 3 anos": partial(sarimax, ordem=(1, 1, 1), ordem_sazonal=(1, 0, 1, 7), janela_dias=3 * 365),
    "SARIMAX(1,0,1)(0,1,1)[7], 3 anos": partial(sarimax, ordem=(1, 0, 1), ordem_sazonal=(0, 1, 1, 7), janela_dias=3 * 365),
    "SARIMAX(1,0,1)(0,1,1)[7], 2 anos": partial(sarimax, ordem=(1, 0, 1), ordem_sazonal=(0, 1, 1, 7), janela_dias=2 * 365),
}


def main() -> None:
    """Compara as candidatas (e, como referência, os outros modelos) nas janelas de validação."""
    configurar_log()
    serie = carregar_serie(SUBSISTEMA_FOCO)
    primeiro_corte_teste = gerar_cortes(serie.index[-1], N_CORTES, PASSO_CORTES, HORIZONTE)[0]
    cortes = gerar_cortes(primeiro_corte_teste, N_CORTES, PASSO_CORTES, HORIZONTE)
    logger.info("Validação: %d cortes, de %s a %s", len(cortes), cortes[0].date(), cortes[-1].date())

    referencias = {nome: MODELOS[nome] for nome in [*BASELINES, "Gradient boosting"]}
    resultados = rodar_backtest(serie, {**CANDIDATAS, **referencias}, cortes, HORIZONTE)
    tabela = tabela_metricas(resultados, referencia=BASELINES[0])
    DIR_REPORTS.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(DIR_REPORTS / "selecao_sarimax_validacao.csv")
    inicio = cortes[0] + pd.Timedelta(days=1)
    logger.info("Validação de %s a %s:\n%s", inicio.date(), primeiro_corte_teste.date(), tabela.round(2).to_string())


if __name__ == "__main__":
    main()
