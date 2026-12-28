"""Transformação: lê os CSVs do ONS, corrige tipos, remove duplicatas e completa dias faltantes."""

import logging
from pathlib import Path

import pandas as pd

from src.config import (
    ANO_FINAL,
    ANO_INICIAL,
    DATA_LIMITE,
    ARQ_CARGA_DIARIA,
    COLUNAS_ONS,
    SUBSISTEMAS,
    configurar_log,
)
from src.extract import caminho_local

logger = logging.getLogger(__name__)


def ler_csv(caminho: Path) -> pd.DataFrame:
    """Lê um CSV anual do ONS (UTF-8, separador ';') com tudo como texto e renomeia as colunas."""
    bruto = pd.read_csv(caminho, sep=";", dtype=str, encoding="utf-8-sig")
    faltando = set(COLUNAS_ONS) - set(bruto.columns)
    if faltando:
        raise ValueError(f"{caminho.name}: colunas ausentes {sorted(faltando)}")
    return bruto[list(COLUNAS_ONS)].rename(columns=COLUNAS_ONS)


def padronizar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Converte tipos: data no formato AAAA-MM-DD e carga em número (aceita vírgula decimal).

    Linhas totalmente vazias são descartadas. Data fora do formato gera erro em vez
    de virar vazio. Carga vazia, não numérica ou menor ou igual a zero vira NaN e
    depois é tratada como dia faltante.
    """
    df = bruto.dropna(how="all").copy()
    df["id_subsistema"] = df["id_subsistema"].str.strip().str.upper()
    df["subsistema"] = df["subsistema"].str.strip()
    df["data"] = pd.to_datetime(df["data"].str.strip().str[:10], format="%Y-%m-%d")
    texto = df["carga_mwmed"].str.strip().str.replace(",", ".", regex=False)
    carga = pd.to_numeric(texto, errors="coerce")
    df["carga_mwmed"] = carga.where(carga > 0)
    return df


def remover_duplicatas(df: pd.DataFrame) -> pd.DataFrame:
    """Remove linhas repetidas de (subsistema, data).

    Se a mesma data aparece mais de uma vez com o mesmo valor, fica uma linha.
    Se aparece com valores diferentes, não há como saber qual vale: o pipeline para.
    """
    sem_repetidas = df.drop_duplicates(subset=["id_subsistema", "data", "carga_mwmed"])
    conflitos = sem_repetidas[sem_repetidas.duplicated(["id_subsistema", "data"], keep=False)]
    if not conflitos.empty:
        exemplos = conflitos[["id_subsistema", "data"]].drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"Mesma data com cargas diferentes: {exemplos}")
    removidas = len(df) - len(sem_repetidas)
    if removidas:
        logger.info("Removidas %d linhas duplicadas", removidas)
    return sem_repetidas


def completar_dias(serie: pd.Series) -> pd.DataFrame:
    """Reindexa a série para todos os dias entre a primeira e a última data.

    Dias sem valor são preenchidos por interpolação linear e marcados em `imputado`.
    """
    serie = serie.sort_index()
    dias = pd.date_range(serie.index.min(), serie.index.max(), freq="D", name="data")
    completa = serie.reindex(dias)
    imputado = completa.isna()
    preenchida = completa.interpolate(method="linear")
    return pd.DataFrame({"carga_mwmed": preenchida, "imputado": imputado})


def montar_carga_diaria(df: pd.DataFrame) -> pd.DataFrame:
    """Tabela final: uma linha por subsistema e dia, sem buracos no calendário.

    Linhas sem carga válida saem antes da checagem de duplicatas; o dia volta
    na reindexação diária como imputado.
    """
    df = remover_duplicatas(df.dropna(subset=["carga_mwmed"]))
    partes = []
    for id_subsistema, grupo in df.groupby("id_subsistema"):
        completa = completar_dias(grupo.set_index("data")["carga_mwmed"])
        completa.insert(0, "id_subsistema", id_subsistema)
        completa.insert(1, "subsistema", SUBSISTEMAS.get(id_subsistema, grupo["subsistema"].iloc[0]))
        partes.append(completa.reset_index())
    return pd.concat(partes, ignore_index=True).sort_values(["id_subsistema", "data"], ignore_index=True)


def carregar_serie(id_subsistema: str, caminho: Path = ARQ_CARGA_DIARIA) -> pd.Series:
    """Lê data/processed/carga_diaria.csv e devolve a série diária de um subsistema."""
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode antes: python -m src.transform")
    df = pd.read_csv(caminho, parse_dates=["data"])
    serie = df[df["id_subsistema"] == id_subsistema].set_index("data")["carga_mwmed"]
    return serie.asfreq("D")


def carregar_todas(caminho: Path = ARQ_CARGA_DIARIA) -> pd.DataFrame:
    """Lê a tabela longa com todos os subsistemas."""
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode antes: python -m src.transform")
    return pd.read_csv(caminho, parse_dates=["data"])


def main() -> None:
    """Lê os anos configurados em data/raw e grava data/processed/carga_diaria.csv."""
    configurar_log()
    brutos = [ler_csv(caminho_local(ano)) for ano in range(ANO_INICIAL, ANO_FINAL + 1)]
    df = padronizar(pd.concat(brutos, ignore_index=True))
    logger.info("Lidas %d linhas de %d arquivos", len(df), len(brutos))
    if DATA_LIMITE is not None:
        df = df[df["data"] <= pd.Timestamp(DATA_LIMITE)]
        logger.info("Usando dados até %s (DATA_LIMITE em src/config.py)", DATA_LIMITE)
    carga = montar_carga_diaria(df)
    for id_subsistema, grupo in carga.groupby("id_subsistema"):
        logger.info(
            "%s: %d dias (%s a %s), %d imputados",
            id_subsistema,
            len(grupo),
            grupo["data"].min().date(),
            grupo["data"].max().date(),
            grupo["imputado"].sum(),
        )
    ARQ_CARGA_DIARIA.parent.mkdir(parents=True, exist_ok=True)
    carga.to_csv(ARQ_CARGA_DIARIA, index=False)
    logger.info("Salvo %s (%d linhas)", ARQ_CARGA_DIARIA.name, len(carga))


if __name__ == "__main__":
    main()
