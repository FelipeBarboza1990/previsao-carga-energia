"""Variáveis de calendário (feriados nacionais, carnaval, pontes) e a base de treino do modelo de gradient boosting."""

from functools import cache

import holidays
import numpy as np
import pandas as pd

# Feriados e pontos facultativos do pacote `holidays` (Brasil, nomes em pt_BR) agrupados
# pelo efeito esperado na carga. "Dia do Servidor Público" fica de fora: quase não
# muda a carga do subsistema.
TIPOS_FACULTATIVOS = {
    "Carnaval": "carnaval",
    "Quarta-feira de Cinzas": "facultativo",
    "Corpus Christi": "facultativo",
    "Véspera de Natal": "vespera",
    "Véspera de Ano-Novo": "vespera",
}

COLUNAS_CALENDARIO = [
    "dia_semana",
    "mes",
    "dia_ano_sin",
    "dia_ano_cos",
    "feriado",
    "carnaval",
    "facultativo",
    "vespera",
    "ponte",
    "fim_de_ano",
]

# Colunas que o SARIMAX recebe como variáveis exógenas (o dia da semana ele já
# modela pela sazonalidade de 7 dias).
COLUNAS_EXOGENAS = ["feriado", "carnaval", "facultativo", "vespera", "ponte", "fim_de_ano"]


@cache
def _feriados_do_ano(ano: int) -> dict[pd.Timestamp, str]:
    """Data -> tipo ('feriado', 'carnaval', 'facultativo' ou 'vespera') de um ano."""
    nacionais = holidays.Brazil(years=ano, categories=("public",), language="pt_BR")
    tipos = {pd.Timestamp(data): "feriado" for data in nacionais}
    opcionais = holidays.Brazil(years=ano, categories=("optional",), language="pt_BR")
    for data, nome in opcionais.items():
        tipo = TIPOS_FACULTATIVOS.get(nome)
        if tipo and pd.Timestamp(data) not in tipos:
            tipos[pd.Timestamp(data)] = tipo
    return tipos


def feriados(anos: range | list[int]) -> pd.Series:
    """Série data -> tipo com feriados nacionais e pontos facultativos dos anos pedidos."""
    tipos: dict[pd.Timestamp, str] = {}
    for ano in anos:
        tipos.update(_feriados_do_ano(int(ano)))
    return pd.Series(tipos, name="tipo").sort_index()


def nomes_feriados_nacionais(anos: range | list[int]) -> pd.Series:
    """Série data -> nome só dos feriados nacionais (usada na análise do efeito de cada feriado)."""
    nomes = {}
    for ano in anos:
        for data, nome in holidays.Brazil(years=int(ano), categories=("public",), language="pt_BR").items():
            nomes[pd.Timestamp(data)] = nome
    return pd.Series(nomes, name="feriado").sort_index()


def calendario(datas: pd.DatetimeIndex) -> pd.DataFrame:
    """Variáveis de calendário para cada data. Dependem só da data, nunca da carga.

    - dia_semana (0 = segunda) e mes;
    - dia_ano_sin/cos: posição no ano em forma circular (31/12 fica perto de 01/01);
    - feriado, carnaval, facultativo, vespera: 1 se a data for desse tipo;
    - ponte: segunda antes de feriado na terça ou sexta depois de feriado na quinta;
    - fim_de_ano: 26 a 30 de dezembro, quando boa parte da indústria e do comércio para.
    """
    datas = pd.DatetimeIndex(datas)
    anos = range(datas.year.min() - 1, datas.year.max() + 2)
    tipos = feriados(anos)
    tipo_do_dia = tipos.reindex(datas)
    datas_feriado = set(tipos.index[tipos == "feriado"])

    um_dia = pd.Timedelta(days=1)
    ponte = [
        (d.day_of_week == 0 and (d + um_dia) in datas_feriado)
        or (d.day_of_week == 4 and (d - um_dia) in datas_feriado)
        for d in datas
    ]
    angulo = 2 * np.pi * (datas.day_of_year - 1) / 365.25
    return pd.DataFrame(
        {
            "dia_semana": datas.day_of_week,
            "mes": datas.month,
            "dia_ano_sin": np.sin(angulo),
            "dia_ano_cos": np.cos(angulo),
            "feriado": (tipo_do_dia == "feriado").astype(int).to_numpy(),
            "carnaval": (tipo_do_dia == "carnaval").astype(int).to_numpy(),
            "facultativo": (tipo_do_dia == "facultativo").astype(int).to_numpy(),
            "vespera": (tipo_do_dia == "vespera").astype(int).to_numpy(),
            "ponte": np.array(ponte, dtype=int),
            "fim_de_ano": ((datas.month == 12) & (datas.day >= 26) & (datas.day <= 30)).astype(int),
        },
        index=datas,
    )


def termos_fourier(datas: pd.DatetimeIndex, ordem: int = 3) -> pd.DataFrame:
    """Senos e cossenos com período de 1 ano: a sazonalidade anual em poucas colunas (para o SARIMAX)."""
    t = (pd.DatetimeIndex(datas).day_of_year.to_numpy() - 1) / 365.25
    colunas = {}
    for k in range(1, ordem + 1):
        colunas[f"sin_{k}"] = np.sin(2 * np.pi * k * t)
        colunas[f"cos_{k}"] = np.cos(2 * np.pi * k * t)
    return pd.DataFrame(colunas, index=datas)


def base_direta(serie: pd.Series, origens: pd.DatetimeIndex, horizonte: int) -> pd.DataFrame:
    """Base para previsão direta: uma linha por (origem T, horizonte h), alvo na data T + h.

    Toda variável que usa a carga é calculada só com dias até a origem T, então a
    mesma linha serve para treino (quando a carga de T + h já é conhecida) e para
    previsão (quando não é). Os valores são divididos pelo nível recente (média dos
    28 dias até T), assim o modelo aprende o formato da curva e não o nível absoluto,
    que muda com o crescimento da carga e com as mudanças de metodologia do ONS.

    Variáveis:
    - h: quantos dias à frente;
    - nivel_7: média dos últimos 7 dias até T / nível;
    - semana_anterior: carga do último dia até T com o mesmo dia da semana do alvo / nível;
    - media_4_semanas: média dos 4 últimos dias até T com o mesmo dia da semana do alvo / nível;
    - ano_anterior: carga 364 dias antes do alvo (mesmo dia da semana) / nível de 364 dias antes;
    - calendário do dia-alvo.
    O alvo é `razao` = carga(T + h) / nível; a previsão em MW médio é razao x nível.
    """
    serie = serie.asfreq("D")
    origens = pd.DatetimeIndex(origens)
    media_28 = serie.rolling(28).mean()
    media_7 = serie.rolling(7).mean()

    hs = np.tile(np.arange(1, horizonte + 1), len(origens))
    origem_linha = origens.repeat(horizonte)
    alvo = origem_linha + pd.to_timedelta(hs, unit="D")
    # Último dia <= T com o mesmo dia da semana do alvo: 7, 14, ... dias antes do alvo.
    recuo_semana = pd.to_timedelta(7 * np.ceil(hs / 7), unit="D")

    def valores(datas: pd.DatetimeIndex, fonte: pd.Series = serie) -> np.ndarray:
        return fonte.reindex(datas).to_numpy(dtype=float)

    nivel = valores(origem_linha, media_28)
    mesmo_dia = [valores(alvo - recuo_semana - pd.Timedelta(days=7 * j)) for j in range(4)]
    base = pd.DataFrame(
        {
            "origem": origem_linha,
            "data": alvo,
            "h": hs,
            "nivel": nivel,
            "nivel_7": valores(origem_linha, media_7) / nivel,
            "semana_anterior": mesmo_dia[0] / nivel,
            "media_4_semanas": np.mean(mesmo_dia, axis=0) / nivel,
            "ano_anterior": valores(alvo - pd.Timedelta(days=364))
            / valores(origem_linha - pd.Timedelta(days=364), media_28),
        }
    )
    cal = calendario(pd.DatetimeIndex(alvo)).reset_index(drop=True)
    base = pd.concat([base, cal], axis=1)
    # O alvo só existe se a data já tiver passado E estiver dentro da série; nunca entra nas variáveis.
    base["razao"] = valores(alvo) / nivel
    return base


COLUNAS_MODELO = [
    "h",
    "nivel_7",
    "semana_anterior",
    "media_4_semanas",
    "ano_anterior",
    *COLUNAS_CALENDARIO,
]
