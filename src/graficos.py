"""Gráficos: lê data/processed e reports/ e salva os PNGs em docs/."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera arquivos sem abrir janela

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.config import DIR_DOCS, DIR_REPORTS, SUBSISTEMA_FOCO, SUBSISTEMAS, configurar_log
from src.modelos import BASELINES
from src.transform import carregar_todas

logger = logging.getLogger(__name__)

FONTE = "Fonte: ONS, Carga de Energia Diária (dados.ons.org.br). Elaboração: Felipe Barboza."
COR_PRINCIPAL = "#1f4e79"
COR_DESTAQUE = "#c0392b"
COR_VERDE = "#2e7d32"
COR_NEUTRA = "#9e9e9e"
CORES_MODELOS = {
    "Ingênuo sazonal (semana anterior)": "#9e9e9e",
    "Média móvel de 4 semanas": "#e69f00",
    "SARIMAX": "#7b3294",
    "Gradient boosting": "#c0392b",
}
NOMES_MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
# Mudanças na forma como o ONS calcula a carga (ver README).
MUDANCAS_METODOLOGIA = {
    pd.Timestamp("2021-03-01"): "mar/2021: inclui usinas\nnão despachadas pelo ONS",
    pd.Timestamp("2023-04-29"): "abr/2023: inclui estimativa\nde geração distribuída (MMGD)",
}


def formatar_numero(valor: float, casas: int = 0) -> str:
    """Formata no padrão brasileiro: 44.919 ou 4,06."""
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def formatar_eixo_mw(eixo: plt.Axes) -> None:
    """Eixo y em milhares de MW médio: '45 mil'."""
    eixo.yaxis.set_major_formatter(FuncFormatter(lambda valor, _: f"{formatar_numero(valor / 1000)} mil"))


def formatar_datas(eixo: plt.Axes, intervalo_meses: int | None = None) -> None:
    """Datas no eixo x como 'jan/2026' (ou só o ano, se não houver intervalo de meses)."""
    if intervalo_meses is None:
        eixo.xaxis.set_major_locator(mdates.YearLocator())
        eixo.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        eixo.xaxis.set_major_locator(mdates.MonthLocator(interval=intervalo_meses))
        eixo.xaxis.set_major_formatter(
            FuncFormatter(lambda valor, _: f"{NOMES_MESES[mdates.num2date(valor).month - 1]}/{mdates.num2date(valor):%y}")
        )


def formatar_dia(eixo: plt.Axes) -> None:
    """Datas no eixo x como '15/12'."""
    eixo.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    eixo.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))


def ler_report(nome: str, **kwargs) -> pd.DataFrame:
    """Lê um CSV de reports/, avisando qual etapa rodar se ele não existir."""
    caminho = DIR_REPORTS / f"{nome}.csv"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode antes: python -m src.pipeline --sem-download")
    return pd.read_csv(caminho, **kwargs)


def salvar(figura: plt.Figure, nome: str) -> Path:
    """Adiciona a fonte no rodapé, salva o PNG em docs/ (150 dpi) e fecha a figura."""
    figura.text(0.01, 0, FONTE, fontsize=8, color="#555555", ha="left", va="top")
    DIR_DOCS.mkdir(parents=True, exist_ok=True)
    caminho = DIR_DOCS / nome
    figura.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(figura)
    logger.info("Salvo %s", caminho.name)
    return caminho


def estilo(eixo: plt.Axes) -> None:
    """Grade leve e sem bordas de cima e da direita."""
    eixo.grid(axis="y", alpha=0.3)
    eixo.spines[["top", "right"]].set_visible(False)


def grafico_serie(serie: pd.Series) -> Path:
    """01: carga diária do Sudeste/Centro-Oeste, média de 365 dias, mudanças de metodologia e queda da COVID."""
    figura, eixo = plt.subplots(figsize=(12, 5.5))
    eixo.plot(serie.index, serie, color=COR_PRINCIPAL, alpha=0.35, linewidth=0.6, label="Carga diária")
    media = serie.rolling(365, center=True).mean()
    eixo.plot(media.index, media, color=COR_PRINCIPAL, linewidth=2.2, label="Média móvel de 365 dias")
    for data, texto in MUDANCAS_METODOLOGIA.items():
        eixo.axvline(data, color=COR_NEUTRA, linestyle=":", linewidth=1.2)
        eixo.text(data, serie.max() * 1.005, texto, fontsize=8, color="#555555", ha="center", va="bottom")
    abril_2020 = serie.loc["2020-04"].mean()
    abril_2019 = serie.loc["2019-04"].mean()
    eixo.annotate(
        f"COVID: abr/2020 {formatar_numero((abril_2020 / abril_2019 - 1) * 100, 1)}%\nem relação a abr/2019",
        xy=(pd.Timestamp("2020-04-15"), abril_2020),
        xytext=(pd.Timestamp("2019-01-15"), 28500),
        fontsize=9,
        color=COR_DESTAQUE,
        arrowprops={"arrowstyle": "->", "color": COR_DESTAQUE},
    )
    pico = serie.idxmax()
    eixo.annotate(
        f"Recorde: {formatar_numero(serie.max())} MWmed\n({pico:%d/%m/%Y})",
        xy=(pico, serie.max()),
        xytext=(pico + pd.Timedelta(days=150), serie.max() + 1500),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#333333"},
    )
    eixo.set_title(
        "Carga de energia diária do subsistema Sudeste/Centro-Oeste, 2018 a 2026",
        loc="left",
        fontsize=13,
        pad=34,
    )
    eixo.set_ylabel("MW médio")
    eixo.set_ylim(top=serie.max() * 1.08)
    formatar_eixo_mw(eixo)
    formatar_datas(eixo)
    estilo(eixo)
    eixo.legend(loc="lower right", frameon=False)
    return salvar(figura, "01_carga_diaria_sudeste.png")


def grafico_sazonalidade() -> Path:
    """02: perfil por dia da semana e por mês."""
    semanal = ler_report("eda_perfil_semanal", index_col=0)["desvio_pct"]
    mensal = ler_report("eda_perfil_mensal", index_col=0)["desvio_pct"]
    figura, (eixo_s, eixo_m) = plt.subplots(1, 2, figsize=(12, 4.8))

    cores = [COR_DESTAQUE if v < 0 else COR_PRINCIPAL for v in semanal]
    eixo_s.bar(semanal.index, semanal, color=cores)
    for x, v in enumerate(semanal):
        eixo_s.text(x, v + (0.4 if v >= 0 else -0.4), f"{formatar_numero(v, 1)}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
    eixo_s.set_title("Dia da semana x média da semana (%)", loc="left", fontsize=11)
    eixo_s.axhline(0, color="#333333", linewidth=0.8)
    eixo_s.set_ylim(semanal.min() - 2.5, semanal.max() + 2.5)

    cores = [COR_DESTAQUE if v < 0 else COR_PRINCIPAL for v in mensal]
    eixo_m.bar(NOMES_MESES, mensal, color=cores)
    for x, v in enumerate(mensal):
        eixo_m.text(x, v + (0.3 if v >= 0 else -0.3), f"{formatar_numero(v, 1)}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    eixo_m.set_title("Mês x média do ano (%), média de 2024 e 2025", loc="left", fontsize=11)
    eixo_m.axhline(0, color="#333333", linewidth=0.8)
    eixo_m.set_ylim(mensal.min() - 2, mensal.max() + 2)

    for eixo in (eixo_s, eixo_m):
        estilo(eixo)
    figura.suptitle("Sazonalidade da carga do Sudeste/Centro-Oeste: semana e ano", x=0.01, ha="left", fontsize=13)
    figura.tight_layout()
    return salvar(figura, "02_sazonalidade_semana_ano.png")


def grafico_feriados_covid() -> Path:
    """03: queda da carga em feriados nacionais (dias úteis) e 2020 x 2019."""
    feriados = ler_report("eda_feriados", index_col=0)
    covid = ler_report("eda_covid_diario", index_col=0, parse_dates=True)["variacao_vs_2019_pct"]
    figura, (eixo_f, eixo_c) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})

    nomes = [n.replace("Dia Nacional de Zumbi e da ", "") for n in feriados.index]
    eixo_f.barh(nomes, feriados["queda_media_pct"], color=COR_DESTAQUE)
    for y, (v, n) in enumerate(zip(feriados["queda_media_pct"], feriados["ocorrencias"])):
        eixo_f.text(v - 0.3, y, f"{formatar_numero(v, 1)}% (n={n})", va="center", ha="right", fontsize=8)
    eixo_f.set_xlim(feriados["queda_media_pct"].min() - 6, 0)
    eixo_f.invert_yaxis()
    eixo_f.set_title("Feriados nacionais em dia útil:\ncarga x mesmo dia da semana anterior e seguinte", loc="left", fontsize=10.5)
    eixo_f.grid(axis="x", alpha=0.3)
    eixo_f.spines[["top", "right"]].set_visible(False)

    eixo_c.plot(covid.index, covid, color=COR_PRINCIPAL, linewidth=1.6)
    eixo_c.fill_between(covid.index, covid, 0, where=covid < 0, color=COR_DESTAQUE, alpha=0.25)
    eixo_c.axhline(0, color="#333333", linewidth=0.8)
    minimo = covid.idxmin()
    eixo_c.annotate(
        f"{formatar_numero(covid.min(), 1)}% ({minimo:%d/%m})",
        xy=(minimo, covid.min()),
        xytext=(minimo + pd.Timedelta(days=40), covid.min() + 1),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#333333"},
    )
    eixo_c.axvline(pd.Timestamp("2020-03-16"), color=COR_NEUTRA, linestyle=":")
    eixo_c.text(pd.Timestamp("2020-03-19"), covid.max() - 1, "início do isolamento\nsocial (meados de mar)", fontsize=8, color="#555555")
    eixo_c.set_title("2020: variação da carga sobre 2019 (média móvel de 28 dias, %)", loc="left", fontsize=10.5)
    formatar_datas(eixo_c, intervalo_meses=2)
    estilo(eixo_c)

    figura.suptitle("Feriados e COVID-2020 na carga do Sudeste/Centro-Oeste", x=0.01, ha="left", fontsize=13)
    figura.tight_layout()
    return salvar(figura, "03_feriados_covid.png")


def grafico_subsistemas(carga: pd.DataFrame) -> Path:
    """04: carga média anual de cada subsistema, com 2018 = 100."""
    anual = ler_report("eda_media_anual", index_col=0)
    anos_completos = anual[anual["dias"] >= 365]
    indice = anos_completos[list(SUBSISTEMAS)] / anos_completos[list(SUBSISTEMAS)].iloc[0] * 100
    figura, eixo = plt.subplots(figsize=(10, 5))
    cores = {"SE": COR_PRINCIPAL, "S": COR_VERDE, "NE": "#e69f00", "N": COR_DESTAQUE}
    for id_subsistema, nome in SUBSISTEMAS.items():
        eixo.plot(indice.index, indice[id_subsistema], marker="o", color=cores[id_subsistema], linewidth=2,
                  label=f"{nome} ({formatar_numero(anos_completos[id_subsistema].iloc[-1])} MWmed em {indice.index[-1]})")
        eixo.text(indice.index[-1] + 0.1, indice[id_subsistema].iloc[-1], formatar_numero(indice[id_subsistema].iloc[-1]),
                  va="center", fontsize=9, color=cores[id_subsistema])
    eixo.set_title(f"Carga média anual por subsistema ({indice.index[0]} = 100)", loc="left", fontsize=13)
    eixo.set_xticks(indice.index)
    eixo.set_ylabel("Índice")
    estilo(eixo)
    eixo.legend(frameon=False, fontsize=9)
    eixo.text(0.01, -0.13, "Anos completos. Parte do crescimento vem das mudanças de metodologia do ONS em 2021 e 2023.",
              transform=eixo.transAxes, fontsize=8, color="#555555")
    return salvar(figura, "04_crescimento_subsistemas.png")


def grafico_backtest() -> Path:
    """05: MAPE de cada modelo no backtest, no total e por janela de 30 dias."""
    metricas = ler_report("backtest_metricas", index_col=0)
    por_corte = ler_report("backtest_mape_por_corte", index_col=0, parse_dates=True)
    figura, (eixo_t, eixo_j) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]})

    ordem = metricas.sort_values("mape_pct", ascending=False)
    eixo_t.barh(ordem.index, ordem["mape_pct"], color=[CORES_MODELOS[m] for m in ordem.index])
    for y, (mape, mae) in enumerate(zip(ordem["mape_pct"], ordem["mae_mwmed"])):
        eixo_t.text(mape + 0.05, y, f"{formatar_numero(mape, 2)}%  |  MAE {formatar_numero(mae)} MWmed", va="center", fontsize=9)
    eixo_t.set_xlim(0, ordem["mape_pct"].max() * 1.75)
    eixo_t.set_title("MAPE nos 360 dias do backtest (menor é melhor)", loc="left", fontsize=11)
    eixo_t.grid(axis="x", alpha=0.3)
    eixo_t.spines[["top", "right"]].set_visible(False)

    inicio_janela = por_corte.index + pd.Timedelta(days=1)
    for modelo in por_corte.columns:
        eixo_j.plot(inicio_janela, por_corte[modelo], marker="o", color=CORES_MODELOS[modelo], label=modelo,
                    linewidth=2.2 if modelo not in BASELINES else 1.4)
    eixo_j.set_title("MAPE por janela de 30 dias (início da janela)", loc="left", fontsize=11)
    eixo_j.set_ylabel("MAPE (%)")
    eixo_j.set_ylim(bottom=0)
    formatar_datas(eixo_j, intervalo_meses=2)
    estilo(eixo_j)
    eixo_j.legend(frameon=False, fontsize=8, ncols=2, loc="lower left")
    figura.suptitle("Backtest com origem móvel: 12 previsões de 30 dias, jan a dez/2026", x=0.01, ha="left", fontsize=13)
    figura.tight_layout()
    return salvar(figura, "05_backtest_mape.png")


def grafico_previsao(serie: pd.Series) -> Path:
    """06: última janela do backtest (previsto x real) e previsão dos próximos 30 dias com intervalo de 80%."""
    metricas = ler_report("backtest_metricas", index_col=0)
    vencedor = metricas.index[0]
    melhor_baseline = metricas.loc[BASELINES, "mape_pct"].idxmin()
    resultados = ler_report("backtest_previsoes", parse_dates=["corte", "data"])
    ultima = resultados[resultados["corte"] == resultados["corte"].max()]
    futuro = ler_report("previsao_30_dias", parse_dates=["data"])
    futuro = futuro[futuro["modelo"] == vencedor]

    inicio = ultima["data"].min() - pd.Timedelta(days=60)
    figura, eixo = plt.subplots(figsize=(13, 5.8))
    real = serie.loc[inicio:]
    eixo.plot(real.index, real, color="#222222", linewidth=1.8, label="Real (ONS)")

    for modelo, estilo_linha in ((melhor_baseline, "--"), (vencedor, "-")):
        janela = ultima[ultima["modelo"] == modelo]
        mape = metricas.loc[modelo, "mape_pct"]
        mape_janela = (abs(janela["real"] - janela["previsao"]) / janela["real"]).mean() * 100
        eixo.plot(janela["data"], janela["previsao"], estilo_linha, color=CORES_MODELOS[modelo], linewidth=1.8,
                  label=f"{modelo}: backtest (MAPE {formatar_numero(mape_janela, 1)}% nesta janela, "
                  f"{formatar_numero(mape, 1)}% no ano)")
        if modelo == vencedor and janela["inferior"].notna().all():
            eixo.fill_between(janela["data"], janela["inferior"], janela["superior"], color=CORES_MODELOS[modelo], alpha=0.12)

    eixo.plot(futuro["data"], futuro["previsao"], color=CORES_MODELOS[vencedor], linewidth=2.4,
              label=f"{vencedor}: previsão {futuro['data'].min():%d/%m/%Y} a {futuro['data'].max():%d/%m/%Y}")
    if futuro["inferior"].notna().all():
        eixo.fill_between(futuro["data"], futuro["inferior"], futuro["superior"], color=CORES_MODELOS[vencedor],
                          alpha=0.25, label="Intervalo de 80%")
    # Espaço livre embaixo para a legenda não cobrir as linhas.
    baixo, alto = eixo.get_ylim()
    eixo.set_ylim(baixo - 0.35 * (alto - baixo), alto + 0.04 * (alto - baixo))
    topo = eixo.get_ylim()[1]
    ultimo_dado = serie.index[-1]
    eixo.axvline(ultimo_dado, color=COR_NEUTRA, linestyle=":")
    eixo.text(ultimo_dado, topo, f" último dado: {ultimo_dado:%d/%m/%Y}", fontsize=9, color="#555555", va="top")
    eixo.axvspan(ultima["data"].min(), ultima["data"].max(), color="#f2f2f2", zorder=0)
    eixo.text(ultima["data"].min(), topo, " última janela do backtest", fontsize=9, color="#555555", va="top")

    eixo.set_title("Dá para prever a carga do Sudeste/Centro-Oeste com 30 dias de antecedência?", loc="left", fontsize=13)
    eixo.set_ylabel("MW médio")
    formatar_eixo_mw(eixo)
    formatar_dia(eixo)
    estilo(eixo)
    eixo.legend(frameon=False, fontsize=8.5, loc="lower left")
    return salvar(figura, "06_previsao_30_dias.png")


def main() -> None:
    """Gera todos os gráficos de docs/."""
    configurar_log()
    carga = carregar_todas()
    serie = carga[carga["id_subsistema"] == SUBSISTEMA_FOCO].set_index("data")["carga_mwmed"].asfreq("D")
    grafico_serie(serie)
    grafico_sazonalidade()
    grafico_feriados_covid()
    grafico_subsistemas(carga)
    grafico_backtest()
    grafico_previsao(serie)


if __name__ == "__main__":
    main()
