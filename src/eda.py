"""Análise exploratória: tendência, sazonalidade semanal e anual, feriados e a queda da COVID em 2020."""

import logging

import pandas as pd

from src.config import DIR_REPORTS, SUBSISTEMA_FOCO, configurar_log
from src.features import feriados, nomes_feriados_nacionais
from src.transform import carregar_todas

logger = logging.getLogger(__name__)

NOMES_DIAS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]


def media_anual(carga: pd.DataFrame) -> pd.DataFrame:
    """Carga média (MW médio) por ano e subsistema, com o número de dias do ano na base."""
    carga = carga.assign(ano=carga["data"].dt.year)
    tabela = carga.pivot_table(index="ano", columns="id_subsistema", values="carga_mwmed", aggfunc="mean")
    tabela["dias"] = carga.groupby("ano")["data"].nunique()
    return tabela


def dias_comuns(serie: pd.Series) -> pd.Series:
    """Remove feriados, pontos facultativos e a semana entre Natal e Ano-Novo."""
    especiais = set(feriados(range(serie.index.year.min(), serie.index.year.max() + 1)).index)
    datas = serie.index
    festas = ((datas.month == 12) & (datas.day >= 24)) | ((datas.month == 1) & (datas.day == 1))
    return serie[~datas.isin(especiais) & ~festas]


def perfil_semanal(serie: pd.Series) -> pd.Series:
    """Quanto cada dia da semana fica acima ou abaixo da média da sua semana, em %.

    Compara cada dia com a média móvel centrada de 7 dias e tira a média por dia da
    semana, só com dias comuns (sem feriados).
    """
    media_7 = serie.rolling(7, center=True).mean()
    desvio = (serie / media_7 - 1) * 100
    desvio = dias_comuns(desvio.dropna())
    perfil = desvio.groupby(desvio.index.day_of_week).mean()
    perfil.index = [NOMES_DIAS[d] for d in perfil.index]
    return perfil.rename("desvio_pct")


def perfil_mensal(serie: pd.Series, anos: list[int]) -> pd.Series:
    """Carga média de cada mês em relação à média do ano, em %, na média dos anos pedidos."""
    serie = serie[serie.index.year.isin(anos)]
    media_mes = serie.groupby([serie.index.year, serie.index.month]).mean()
    media_ano = serie.groupby(serie.index.year).mean()
    desvio = (media_mes / media_ano.reindex(media_mes.index.get_level_values(0)).to_numpy() - 1) * 100
    perfil = desvio.groupby(level=1).mean()
    perfil.index.name = "mes"
    return perfil.rename("desvio_pct")


def efeito_feriados(serie: pd.Series) -> pd.DataFrame:
    """Queda da carga em cada feriado nacional que caiu de segunda a sexta.

    Compara o feriado com a média do mesmo dia da semana uma semana antes e uma
    semana depois (que não podem ser feriado nem ponto facultativo).
    """
    anos = range(serie.index.year.min(), serie.index.year.max() + 1)
    nomes = nomes_feriados_nacionais(anos)
    especiais = set(feriados(anos).index)
    semana = pd.Timedelta(days=7)
    linhas = []
    for data, nome in nomes.items():
        antes, depois = data - semana, data + semana
        if data.day_of_week >= 5 or not {antes, depois} <= set(serie.index):
            continue
        if antes in especiais or depois in especiais:
            continue
        referencia = (serie[antes] + serie[depois]) / 2
        linhas.append({"data": data, "feriado": nome, "queda_pct": (serie[data] / referencia - 1) * 100})
    return pd.DataFrame(linhas)


def resumo_feriados(efeitos: pd.DataFrame) -> pd.DataFrame:
    """Queda média por feriado, da maior para a menor."""
    return (
        efeitos.groupby("feriado")["queda_pct"]
        .agg(queda_media_pct="mean", ocorrencias="count")
        .sort_values("queda_media_pct")
    )


def covid_2020(serie: pd.Series) -> pd.DataFrame:
    """Cada dia de 2020 comparado a 364 dias antes (2019, mesmo dia da semana), em média móvel de 28 dias."""
    media_28 = serie.rolling(28).mean()
    variacao = (media_28 / media_28.shift(364) - 1) * 100
    return variacao.loc["2020-01-01":"2020-12-31"].rename("variacao_vs_2019_pct").to_frame()


def covid_mensal(serie: pd.Series) -> pd.Series:
    """Variação da carga média de cada mês de 2020 contra o mesmo mês de 2019, em %."""
    mensal = serie.resample("MS").mean()
    variacao = (mensal / mensal.shift(12) - 1) * 100
    return variacao.loc["2020"].rename("variacao_vs_2019_pct")


def main() -> None:
    """Calcula as tabelas da análise exploratória e grava em reports/."""
    configurar_log()
    carga = carregar_todas()
    serie = carga[carga["id_subsistema"] == SUBSISTEMA_FOCO].set_index("data")["carga_mwmed"].asfreq("D")
    DIR_REPORTS.mkdir(parents=True, exist_ok=True)

    anual = media_anual(carga)
    anual.to_csv(DIR_REPORTS / "eda_media_anual.csv")
    logger.info("Média anual (MW médio):\n%s", anual.round(0).to_string())

    semanal = perfil_semanal(serie)
    semanal.to_csv(DIR_REPORTS / "eda_perfil_semanal.csv")
    logger.info("Perfil semanal (%%):\n%s", semanal.round(1).to_string())

    mensal = perfil_mensal(serie, anos=[2024, 2025])
    mensal.to_csv(DIR_REPORTS / "eda_perfil_mensal.csv")
    logger.info("Perfil mensal 2024-2025 (%%):\n%s", mensal.round(1).to_string())

    efeitos = efeito_feriados(serie)
    efeitos.to_csv(DIR_REPORTS / "eda_feriados_ocorrencias.csv", index=False)
    resumo = resumo_feriados(efeitos)
    resumo.to_csv(DIR_REPORTS / "eda_feriados.csv")
    logger.info(
        "Feriados em dia útil: %d ocorrências, queda média %.1f%%\n%s",
        len(efeitos),
        efeitos["queda_pct"].mean(),
        resumo.round(1).to_string(),
    )

    covid_2020(serie).to_csv(DIR_REPORTS / "eda_covid_diario.csv")
    covid = covid_mensal(serie)
    covid.to_csv(DIR_REPORTS / "eda_covid_mensal.csv")
    logger.info("2020 x 2019 por mês (%%):\n%s", covid.round(1).to_string())

    pico = serie.idxmax()
    logger.info("Maior carga diária da série: %.0f MW médio em %s", serie.max(), pico.date())


if __name__ == "__main__":
    main()
