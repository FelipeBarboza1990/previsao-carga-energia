import numpy as np
import pandas as pd
import pytest

from src.transform import completar_dias, ler_csv, montar_carga_diaria, padronizar, remover_duplicatas


def bruto(linhas: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(linhas, columns=["id_subsistema", "subsistema", "data", "carga_mwmed"], dtype=object)


def test_ler_csv_com_bom_e_ponto_e_virgula(tmp_path):
    arquivo = tmp_path / "CARGA_ENERGIA_2026.csv"
    arquivo.write_text(
        "\ufeffid_subsistema;nom_subsistema;din_instante;val_cargaenergiamwmed\n"
        "SE;Sudeste/Centro-Oeste;2026-01-01;40463.7935\n",
        encoding="utf-8",
    )
    df = ler_csv(arquivo)
    assert list(df.columns) == ["id_subsistema", "subsistema", "data", "carga_mwmed"]
    assert df.iloc[0]["carga_mwmed"] == "40463.7935"


def test_ler_csv_sem_coluna_de_carga_gera_erro(tmp_path):
    arquivo = tmp_path / "x.csv"
    arquivo.write_text("id_subsistema;nom_subsistema;din_instante\nSE;Sudeste;2026-01-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val_cargaenergiamwmed"):
        ler_csv(arquivo)


def test_padronizar_tipos_virgula_decimal_e_valores_invalidos():
    df = padronizar(
        bruto(
            [
                (" se ", "Sudeste/Centro-Oeste", "2026-01-01", "40463,5"),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-02T00:00:00", "41000.25"),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-03", "0"),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-04", "n/d"),
                (None, None, None, None),
            ]
        )
    )
    assert len(df) == 4  # linha totalmente vazia sai
    assert df["id_subsistema"].tolist() == ["SE"] * 4
    assert df["data"].tolist()[:2] == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]
    assert df["carga_mwmed"].iloc[0] == 40463.5
    assert df["carga_mwmed"].iloc[1] == 41000.25
    assert df["carga_mwmed"].iloc[2:].isna().all()  # zero e texto viram NaN


def test_padronizar_data_fora_do_formato_gera_erro():
    with pytest.raises(ValueError):
        padronizar(bruto([("SE", "Sudeste", "01/02/2026", "40000")]))


def test_remover_duplicatas_identicas_e_erro_em_conflito():
    df = padronizar(
        bruto(
            [
                ("SE", "Sudeste", "2026-01-01", "40000"),
                ("SE", "Sudeste", "2026-01-01", "40000"),
                ("S", "Sul", "2026-01-01", "40000"),
            ]
        )
    )
    assert len(remover_duplicatas(df)) == 2

    conflito = padronizar(bruto([("SE", "Sudeste", "2026-01-01", "40000"), ("SE", "Sudeste", "2026-01-01", "41000")]))
    with pytest.raises(ValueError, match="cargas diferentes"):
        remover_duplicatas(conflito)


def test_completar_dias_interpola_e_marca_imputado():
    serie = pd.Series(
        [100.0, 130.0, 110.0],
        index=pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-05"]),
    )
    completa = completar_dias(serie)
    assert completa.index.tolist() == list(pd.date_range("2026-01-01", "2026-01-05"))
    np.testing.assert_allclose(completa["carga_mwmed"], [100, 110, 120, 130, 110])
    assert completa["imputado"].tolist() == [False, True, True, False, False]


def test_montar_carga_diaria_prefere_valor_valido_e_separa_subsistemas():
    df = padronizar(
        bruto(
            [
                ("SE", "Sudeste/Centro-Oeste", "2026-01-01", "40000"),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-02", ""),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-02", "42000"),
                ("SE", "Sudeste/Centro-Oeste", "2026-01-03", "44000"),
                ("S", "Sul", "2026-01-01", "11000"),
                ("S", "Sul", "2026-01-03", "13000"),
            ]
        )
    )
    carga = montar_carga_diaria(df)
    se = carga[carga["id_subsistema"] == "SE"]
    sul = carga[carga["id_subsistema"] == "S"]
    assert se["carga_mwmed"].tolist() == [40000, 42000, 44000]
    assert not se["imputado"].any()
    assert sul["carga_mwmed"].tolist() == [11000, 12000, 13000]
    assert sul["imputado"].tolist() == [False, True, False]
    assert set(carga["subsistema"]) == {"Sudeste/Centro-Oeste", "Sul"}
