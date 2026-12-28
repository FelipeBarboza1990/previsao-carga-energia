"""Backtest com origem móvel (rolling origin) e previsão dos próximos 30 dias.

Para cada corte, cada modelo recebe só a carga até o corte, prevê os 30 dias
seguintes e a previsão é comparada com o que aconteceu. No fim, todos os modelos
são treinados com a série inteira para prever os 30 dias depois do último dado.
"""

import logging
from collections.abc import Callable

import pandas as pd

from src.config import (
    DIR_REPORTS,
    HORIZONTE,
    N_CORTES,
    PASSO_CORTES,
    SUBSISTEMA_FOCO,
    configurar_log,
)
from src.metricas import resumo
from src.modelos import BASELINES, MODELOS
from src.transform import carregar_serie

logger = logging.getLogger(__name__)

Modelo = Callable[[pd.Series, int], pd.DataFrame]


def gerar_cortes(ultima_data: pd.Timestamp, n_cortes: int, passo: int, horizonte: int) -> list[pd.Timestamp]:
    """Datas de corte (último dia conhecido) do mais antigo para o mais recente.

    O último corte fica `horizonte` dias antes da última data, para a última janela
    terminar exatamente no último dado. Os demais recuam `passo` dias cada.
    """
    if n_cortes < 1 or passo < 1 or horizonte < 1:
        raise ValueError("n_cortes, passo e horizonte precisam ser positivos")
    ultimo_corte = pd.Timestamp(ultima_data) - pd.Timedelta(days=horizonte)
    return [ultimo_corte - pd.Timedelta(days=passo * k) for k in range(n_cortes - 1, -1, -1)]


def dividir(serie: pd.Series, corte: pd.Timestamp, horizonte: int) -> tuple[pd.Series, pd.Series]:
    """Treino = tudo até o corte (inclusive); teste = os `horizonte` dias seguintes."""
    treino = serie.loc[:corte]
    teste = serie.loc[corte + pd.Timedelta(days=1) : corte + pd.Timedelta(days=horizonte)]
    if len(teste) != horizonte:
        raise ValueError(f"Corte {corte.date()}: só há {len(teste)} dias depois do corte, eram precisos {horizonte}")
    return treino, teste


def rodar_backtest(
    serie: pd.Series, modelos: dict[str, Modelo], cortes: list[pd.Timestamp], horizonte: int
) -> pd.DataFrame:
    """Uma linha por corte, modelo e dia previsto, com o valor real ao lado."""
    linhas = []
    for corte in cortes:
        treino, teste = dividir(serie, corte, horizonte)
        for nome, modelo in modelos.items():
            previsao = modelo(treino, horizonte)
            if not previsao.index.equals(teste.index):
                raise ValueError(f"{nome}: datas previstas não batem com a janela de teste de {corte.date()}")
            bloco = previsao.assign(corte=corte, modelo=nome, real=teste.to_numpy())
            bloco["h"] = range(1, horizonte + 1)
            linhas.append(bloco.rename_axis("data").reset_index())
        logger.info("Corte %s concluído", corte.date())
    colunas = ["corte", "modelo", "data", "h", "real", "previsao", "inferior", "superior"]
    return pd.concat(linhas, ignore_index=True)[colunas]


def tabela_metricas(resultados: pd.DataFrame, referencia: str) -> pd.DataFrame:
    """MAE, MAPE e cobertura por modelo, do melhor para o pior MAPE, com o ganho sobre a referência."""
    tabela = resultados.groupby("modelo", sort=False).apply(resumo, include_groups=False)
    mape_ref = tabela.loc[referencia, "mape_pct"]
    tabela["reducao_mape_vs_ingenuo_pct"] = (1 - tabela["mape_pct"] / mape_ref) * 100
    return tabela.sort_values("mape_pct")


def metricas_por_corte(resultados: pd.DataFrame) -> pd.DataFrame:
    """MAPE de cada modelo em cada janela de 30 dias."""
    tabela = resultados.groupby(["corte", "modelo"], sort=False).apply(resumo, include_groups=False)
    return tabela["mape_pct"].unstack("modelo")


def metricas_por_semana(resultados: pd.DataFrame) -> pd.DataFrame:
    """MAPE por faixa de antecedência (dias 1-7, 8-14, 15-21, 22-30)."""
    faixas = pd.cut(resultados["h"], bins=[0, 7, 14, 21, 30], labels=["1-7", "8-14", "15-21", "22-30"])
    tabela = resultados.groupby([faixas, "modelo"], observed=True, sort=False).apply(resumo, include_groups=False)
    return tabela["mape_pct"].unstack("modelo")


def prever_futuro(serie: pd.Series, modelos: dict[str, Modelo], horizonte: int) -> pd.DataFrame:
    """Previsão de todos os modelos para os `horizonte` dias depois do último dado."""
    partes = [modelo(serie, horizonte).assign(modelo=nome) for nome, modelo in modelos.items()]
    return pd.concat(partes).rename_axis("data").reset_index()[["modelo", "data", "previsao", "inferior", "superior"]]


def main() -> None:
    """Roda o backtest do subsistema Sudeste/Centro-Oeste e grava os resultados em reports/."""
    configurar_log()
    serie = carregar_serie(SUBSISTEMA_FOCO)
    cortes = gerar_cortes(serie.index[-1], N_CORTES, PASSO_CORTES, HORIZONTE)
    logger.info("Backtest: %d cortes, de %s a %s", len(cortes), cortes[0].date(), cortes[-1].date())

    resultados = rodar_backtest(serie, MODELOS, cortes, HORIZONTE)
    metricas = tabela_metricas(resultados, referencia=BASELINES[0])
    DIR_REPORTS.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(DIR_REPORTS / "backtest_previsoes.csv", index=False)
    metricas.to_csv(DIR_REPORTS / "backtest_metricas.csv")
    metricas_por_corte(resultados).to_csv(DIR_REPORTS / "backtest_mape_por_corte.csv")
    metricas_por_semana(resultados).to_csv(DIR_REPORTS / "backtest_mape_por_antecedencia.csv")
    logger.info("Métricas do backtest:\n%s", metricas.round(2).to_string())

    futuro = prever_futuro(serie, MODELOS, HORIZONTE)
    futuro.to_csv(DIR_REPORTS / "previsao_30_dias.csv", index=False)
    logger.info("Previsão de %s a %s salva", futuro["data"].min().date(), futuro["data"].max().date())


if __name__ == "__main__":
    main()
