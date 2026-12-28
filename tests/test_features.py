import numpy as np
import pandas as pd
import pytest

from src.features import COLUNAS_MODELO, base_direta, calendario


@pytest.fixture
def serie():
    """Dois anos de carga sintética: tendência, padrão semanal e ruído."""
    datas = pd.date_range("2024-01-01", periods=800, freq="D")
    rng = np.random.default_rng(0)
    semanal = np.array([1.0, 1.04, 1.05, 1.05, 1.03, 0.95, 0.85])[datas.day_of_week]
    valores = 40000 * (1 + 0.0001 * np.arange(800)) * semanal + rng.normal(0, 300, 800)
    return pd.Series(valores, index=datas)


def test_calendario_feriados_carnaval_ponte_e_fim_de_ano():
    datas = pd.to_datetime(
        ["2026-04-21", "2026-04-20", "2026-02-16", "2026-02-18", "2026-12-24", "2026-12-28", "2025-11-21", "2026-03-10"]
    )
    cal = calendario(datas)
    assert cal.loc["2026-04-21", "feriado"] == 1  # Tiradentes (terça)
    assert cal.loc["2026-04-20", "ponte"] == 1  # segunda antes de feriado na terça
    assert cal.loc["2026-02-16", "carnaval"] == 1
    assert cal.loc["2026-02-18", "facultativo"] == 1  # Quarta-feira de Cinzas
    assert cal.loc["2026-12-24", "vespera"] == 1
    assert cal.loc["2026-12-28", "fim_de_ano"] == 1
    assert cal.loc["2025-11-21", "ponte"] == 1  # sexta depois da Consciência Negra (quinta)
    dia_comum = cal.loc["2026-03-10"]
    assert dia_comum[["feriado", "carnaval", "facultativo", "vespera", "ponte", "fim_de_ano"]].sum() == 0
    assert dia_comum["dia_semana"] == 1 and dia_comum["mes"] == 3


def test_base_direta_usa_so_o_passado(serie):
    """As variáveis de uma origem T não mudam quando a carga depois de T é apagada ou alterada."""
    origens = serie.index[400:410]
    completa = base_direta(serie, origens, horizonte=30)

    truncada = serie.loc[: origens[-1]]
    alterada = serie.copy()
    alterada.loc[origens[-1] + pd.Timedelta(days=1) :] *= 3

    for outra in (truncada, alterada):
        base = base_direta(outra, origens, horizonte=30)
        ultima_origem = base["origem"] == origens[-1]
        pd.testing.assert_frame_equal(
            base.loc[ultima_origem, COLUNAS_MODELO + ["nivel"]],
            completa.loc[ultima_origem, COLUNAS_MODELO + ["nivel"]],
        )
    # Com a série truncada, o alvo da última origem é desconhecido (NaN) e não vira variável.
    assert base_direta(truncada, origens[-1:], 30)["razao"].isna().all()


def test_base_direta_semana_anterior_aponta_para_o_dia_certo(serie):
    origem = serie.index[500]
    base = base_direta(serie, [origem], horizonte=30).set_index("h")
    nivel = serie.loc[origem - pd.Timedelta(days=27) : origem].mean()
    for h, recuo in [(1, 6), (7, 0), (8, 6), (14, 0), (30, 5)]:
        esperado = serie[origem - pd.Timedelta(days=recuo)] / nivel
        assert base.loc[h, "semana_anterior"] == pytest.approx(esperado)
        # o dia de referência tem o mesmo dia da semana do alvo
        assert (origem - pd.Timedelta(days=recuo)).day_of_week == base.loc[h, "data"].day_of_week
    assert base.loc[1, "razao"] == pytest.approx(serie[origem + pd.Timedelta(days=1)] / nivel)


def test_base_direta_ano_anterior_tem_mesmo_dia_da_semana(serie):
    origem = serie.index[500]
    base = base_direta(serie, [origem], horizonte=30)
    alvo = base.loc[0, "data"]
    nivel_ano_anterior = serie.loc[origem - pd.Timedelta(days=364 + 27) : origem - pd.Timedelta(days=364)].mean()
    assert base.loc[0, "ano_anterior"] == pytest.approx(serie[alvo - pd.Timedelta(days=364)] / nivel_ano_anterior)
