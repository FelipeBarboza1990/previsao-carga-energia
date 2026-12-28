import numpy as np
import pandas as pd
import pytest

from src.backtest import dividir, gerar_cortes, rodar_backtest, tabela_metricas
from src.metricas import mape
from src.modelos import datas_futuras, gradient_boosting, ingenuo_sazonal, media_movel_4_semanas


@pytest.fixture
def serie():
    datas = pd.date_range("2024-01-01", periods=600, freq="D")
    semanal = np.array([1.0, 1.04, 1.05, 1.05, 1.03, 0.95, 0.85])[datas.day_of_week]
    return pd.Series(40000 * semanal * (1 + 0.0002 * np.arange(600)), index=datas)


def test_gerar_cortes_termina_uma_janela_antes_do_ultimo_dado():
    cortes = gerar_cortes(pd.Timestamp("2026-12-25"), n_cortes=3, passo=30, horizonte=30)
    assert cortes == [pd.Timestamp("2026-09-26"), pd.Timestamp("2026-10-26"), pd.Timestamp("2026-11-25")]


def test_gerar_cortes_rejeita_parametros_invalidos():
    with pytest.raises(ValueError):
        gerar_cortes(pd.Timestamp("2026-12-25"), n_cortes=0, passo=30, horizonte=30)


def test_dividir_separa_passado_e_futuro_sem_sobreposicao(serie):
    corte = pd.Timestamp("2025-06-30")
    treino, teste = dividir(serie, corte, horizonte=30)
    assert treino.index.max() == corte
    assert teste.index.min() == corte + pd.Timedelta(days=1)
    assert len(teste) == 30
    assert treino.index.intersection(teste.index).empty


def test_dividir_sem_dias_suficientes_gera_erro(serie):
    with pytest.raises(ValueError, match="só há 10 dias"):
        dividir(serie, serie.index[-11], horizonte=30)


def test_rodar_backtest_entrega_ao_modelo_so_o_passado(serie):
    cortes = gerar_cortes(serie.index[-1], n_cortes=3, passo=30, horizonte=30)
    vistos = []

    def espiao(historico: pd.Series, horizonte: int) -> pd.DataFrame:
        vistos.append(historico.index.max())
        return pd.DataFrame(
            {"previsao": historico.iloc[-1], "inferior": np.nan, "superior": np.nan},
            index=datas_futuras(historico, horizonte),
        )

    resultados = rodar_backtest(serie, {"espiao": espiao}, cortes, horizonte=30)
    assert vistos == cortes
    assert len(resultados) == 3 * 30
    primeira = resultados[resultados["corte"] == cortes[0]]
    assert primeira["real"].tolist() == serie.loc[cortes[0] + pd.Timedelta(days=1) :].iloc[:30].tolist()
    assert primeira["h"].tolist() == list(range(1, 31))


def test_tabela_metricas_ordena_e_compara_com_a_referencia():
    resultados = pd.DataFrame(
        {
            "modelo": ["ref", "ref", "bom", "bom"],
            "real": [100.0, 100.0, 100.0, 100.0],
            "previsao": [110.0, 90.0, 105.0, 95.0],
            "inferior": np.nan,
            "superior": np.nan,
        }
    )
    tabela = tabela_metricas(resultados, referencia="ref")
    assert tabela.index.tolist() == ["bom", "ref"]
    assert tabela.loc["bom", "reducao_mape_vs_ingenuo_pct"] == pytest.approx(50.0)


def test_baselines_repetem_o_padrao_semanal(serie):
    historico = serie.iloc[:400]
    semana = historico.iloc[-7:].to_numpy()
    previsao = ingenuo_sazonal(historico, 14)
    assert previsao.index[0] == historico.index[-1] + pd.Timedelta(days=1)
    np.testing.assert_allclose(previsao["previsao"].to_numpy(), np.tile(semana, 2))

    media = media_movel_4_semanas(historico, 7)
    for data, valor in media["previsao"].items():
        mesmos_dias = [historico[data - pd.Timedelta(days=7 * k)] for k in range(1, 5)]
        assert valor == pytest.approx(np.mean(mesmos_dias))


def test_gradient_boosting_aprende_padrao_semanal(serie):
    historico, real = dividir(serie, serie.index[-31], horizonte=30)
    previsao = gradient_boosting(historico, 30)
    assert previsao.index.equals(real.index)
    assert mape(real, previsao["previsao"]) < 2.0
    assert (previsao["inferior"] <= previsao["superior"]).all()
