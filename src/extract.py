"""Extração: baixa os CSVs anuais de carga de energia diária do ONS."""

import argparse
import logging
import time
from datetime import date
from pathlib import Path

import requests

from src.config import ANO_FINAL, ANO_INICIAL, DIR_RAW, URL_CSV_ANO, configurar_log

logger = logging.getLogger(__name__)

# O bucket do ONS aceita qualquer cliente, mas um User-Agent de navegador evita
# bloqueio de proxies e firewalls corporativos.
CABECALHOS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def caminho_local(ano: int) -> Path:
    """Arquivo em data/raw para o ano: data/raw/CARGA_ENERGIA_2026.csv."""
    return DIR_RAW / f"CARGA_ENERGIA_{ano}.csv"


def baixar_arquivo(url: str, destino: Path, tentativas: int = 3) -> Path:
    """Baixa `url` para `destino`, tentando de novo se a resposta falhar ou vier vazia."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    for tentativa in range(1, tentativas + 1):
        try:
            resposta = requests.get(url, headers=CABECALHOS, timeout=60)
            resposta.raise_for_status()
            if not resposta.content:
                raise ValueError("resposta vazia (0 bytes)")
            destino.write_bytes(resposta.content)
            logger.info("Baixado %s (%d KB)", destino.name, len(resposta.content) // 1024)
            return destino
        except (requests.RequestException, ValueError) as erro:
            logger.warning("Tentativa %d/%d falhou para %s: %s", tentativa, tentativas, url, erro)
            if tentativa < tentativas:
                time.sleep(2 * tentativa)
    raise RuntimeError(f"Não foi possível baixar {url} após {tentativas} tentativas")


def main(atualizar_ano_corrente: bool = False) -> None:
    """Baixa os anos que faltam em data/raw.

    O arquivo do ano corrente muda todo dia; com `atualizar_ano_corrente` ele é
    baixado de novo mesmo que já exista.
    """
    configurar_log()
    ano_corrente = date.today().year
    for ano in range(ANO_INICIAL, ANO_FINAL + 1):
        destino = caminho_local(ano)
        if destino.exists() and not (atualizar_ano_corrente and ano == ano_corrente):
            logger.info("Já existe, pulando: %s", destino.name)
            continue
        baixar_arquivo(URL_CSV_ANO.format(ano=ano), destino)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--atualizar",
        action="store_true",
        help="baixa de novo o arquivo do ano corrente (o ONS atualiza todo dia)",
    )
    main(parser.parse_args().atualizar)
