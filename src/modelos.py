"""Modelos de previsão. Todos recebem só o histórico até a origem e devolvem os próximos `horizonte` dias.

Saída comum: DataFrame indexado pelas datas futuras, com `previsao`, `inferior` e
`superior` (intervalo de 80%; NaN nos baselines, que não têm intervalo).
"""

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import (
    JANELA_SARIMAX_DIAS,
    ORDEM_SARIMAX,
    ORDEM_SAZONAL_SARIMAX,
    QUANTIS_INTERVALO,
    SEMENTE,
)
from src.features import COLUNAS_EXOGENAS, COLUNAS_MODELO, base_direta, calendario, termos_fourier

logger = logging.getLogger(__name__)


def datas_futuras(historico: pd.Series, horizonte: int) -> pd.DatetimeIndex:
    """Os `horizonte` dias seguintes ao último dia do histórico."""
    return pd.date_range(historico.index[-1] + pd.Timedelta(days=1), periods=horizonte, freq="D", name="data")


def _saida(datas: pd.DatetimeIndex, previsao, inferior=np.nan, superior=np.nan) -> pd.DataFrame:
    return pd.DataFrame({"previsao": previsao, "inferior": inferior, "superior": superior}, index=datas)


def ingenuo_sazonal(historico: pd.Series, horizonte: int) -> pd.DataFrame:
    """Baseline: repete a última semana (o alvo recebe a carga do mesmo dia da semana mais recente)."""
    ultima_semana = historico.iloc[-7:].to_numpy()
    return _saida(datas_futuras(historico, horizonte), np.resize(ultima_semana, horizonte))


def media_movel_4_semanas(historico: pd.Series, horizonte: int) -> pd.DataFrame:
    """Baseline: para cada dia da semana, a média das últimas 4 ocorrências (média móvel de 28 dias por dia da semana)."""
    ultimas_4 = historico.iloc[-28:].to_numpy().reshape(4, 7).mean(axis=0)
    return _saida(datas_futuras(historico, horizonte), np.resize(ultimas_4, horizonte))


def _exogenas(datas: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.concat([calendario(datas)[COLUNAS_EXOGENAS], termos_fourier(datas)], axis=1).astype(float)


def sarimax(
    historico: pd.Series,
    horizonte: int,
    ordem: tuple[int, int, int] = ORDEM_SARIMAX,
    ordem_sazonal: tuple[int, int, int, int] = ORDEM_SAZONAL_SARIMAX,
    janela_dias: int = JANELA_SARIMAX_DIAS,
) -> pd.DataFrame:
    """SARIMAX no log da carga, com feriados, pontes e sazonalidade anual (Fourier) como exógenas.

    Padrão: SARIMAX(1,0,1)(0,1,1)[7] com os últimos 2 anos do histórico; a escolha
    entre as candidatas está em `src/selecao_sarimax.py`. O intervalo de 80% vem do
    próprio modelo.
    """
    treino = historico.iloc[-janela_dias:]
    futuro = datas_futuras(historico, horizonte)
    modelo = SARIMAX(
        np.log(treino.to_numpy()),
        exog=_exogenas(treino.index),
        order=ordem,
        seasonal_order=ordem_sazonal,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        ajuste = modelo.fit(disp=False, maxiter=200)
    previsao = ajuste.get_forecast(horizonte, exog=_exogenas(futuro))
    alfa = 1 - (QUANTIS_INTERVALO[1] - QUANTIS_INTERVALO[0])
    limites = np.asarray(previsao.conf_int(alpha=alfa))
    return _saida(
        futuro,
        np.exp(np.asarray(previsao.predicted_mean)),
        np.exp(limites[:, 0]),
        np.exp(limites[:, 1]),
    )


def _gbm(perda: str, quantil: float | None = None) -> HistGradientBoostingRegressor:
    parametros = {"loss": perda, "max_iter": 300, "learning_rate": 0.05, "random_state": SEMENTE}
    if quantil is not None:
        parametros["quantile"] = quantil
    return HistGradientBoostingRegressor(**parametros)


def gradient_boosting(historico: pd.Series, horizonte: int) -> pd.DataFrame:
    """Gradient boosting (HistGradientBoostingRegressor) com previsão direta para os 30 dias.

    Treina com todas as origens do histórico cujo alvo já é conhecido (ver
    `features.base_direta`). O intervalo de 80% vem de dois modelos extras com perda
    quantílica (10% e 90%).
    """
    historico = historico.asfreq("D")
    base = base_direta(historico, historico.index, horizonte)
    treino = base.dropna(subset=[*COLUNAS_MODELO, "razao"])
    futuro = base_direta(historico, historico.index[-1:], horizonte)
    if futuro[COLUNAS_MODELO].isna().any().any():
        raise ValueError("Histórico curto demais para montar as variáveis (precisa de mais de 1 ano)")

    x_treino, y_treino = treino[COLUNAS_MODELO], treino["razao"]
    x_futuro = futuro[COLUNAS_MODELO]
    nivel = futuro["nivel"].to_numpy()
    previsao = _gbm("squared_error").fit(x_treino, y_treino).predict(x_futuro) * nivel
    inferior = _gbm("quantile", QUANTIS_INTERVALO[0]).fit(x_treino, y_treino).predict(x_futuro) * nivel
    superior = _gbm("quantile", QUANTIS_INTERVALO[1]).fit(x_treino, y_treino).predict(x_futuro) * nivel
    return _saida(pd.DatetimeIndex(futuro["data"], name="data"), previsao, inferior, superior)


MODELOS = {
    "Ingênuo sazonal (semana anterior)": ingenuo_sazonal,
    "Média móvel de 4 semanas": media_movel_4_semanas,
    "SARIMAX": sarimax,
    "Gradient boosting": gradient_boosting,
}
BASELINES = ["Ingênuo sazonal (semana anterior)", "Média móvel de 4 semanas"]
