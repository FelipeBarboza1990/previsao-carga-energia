import pandas as pd
import pytest

from src.metricas import cobertura, mae, mape, resumo


def test_mae_e_mape_com_valores_conhecidos():
    real = [100.0, 200.0, 400.0]
    previsto = [110.0, 180.0, 400.0]
    assert mae(real, previsto) == pytest.approx(10.0)  # (10 + 20 + 0) / 3
    assert mape(real, previsto) == pytest.approx(20 / 3)  # (10% + 10% + 0%) / 3


def test_mape_e_simetrico_no_sinal_do_erro():
    assert mape([100.0], [90.0]) == mape([100.0], [110.0]) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("real", "previsto", "mensagem"),
    [
        ([0.0, 100.0], [1.0, 100.0], "igual a zero"),
        ([100.0, 100.0], [100.0], "Tamanhos diferentes"),
        ([], [], "Sem valores"),
        ([100.0, float("nan")], [100.0, 100.0], "NaN"),
    ],
)
def test_mape_rejeita_entradas_invalidas(real, previsto, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        mape(real, previsto)


def test_cobertura_conta_limites_como_dentro():
    assert cobertura([10, 20, 30, 40], [10, 15, 31, 0], [12, 20, 35, 39]) == pytest.approx(50.0)


def test_resumo_sem_intervalo_deixa_cobertura_vazia():
    grupo = pd.DataFrame({"real": [100.0, 200.0], "previsao": [100.0, 220.0], "inferior": float("nan"), "superior": float("nan")})
    linha = resumo(grupo)
    assert linha["mae_mwmed"] == pytest.approx(10.0)
    assert linha["mape_pct"] == pytest.approx(5.0)
    assert pd.isna(linha["cobertura_80_pct"])
