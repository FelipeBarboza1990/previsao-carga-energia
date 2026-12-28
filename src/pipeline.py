"""Roda o projeto completo: extração, transformação, análise exploratória, backtest, previsão e gráficos.

Uso:
    python -m src.pipeline                 # baixa o que falta em data/raw e refaz tudo
    python -m src.pipeline --atualizar     # baixa de novo o arquivo do ano corrente (o ONS atualiza todo dia)
    python -m src.pipeline --sem-download  # usa só os arquivos que já estão em data/raw
"""

import argparse
import logging

from src import backtest, eda, extract, graficos, transform
from src.config import configurar_log

logger = logging.getLogger(__name__)


def main() -> None:
    """Executa as etapas em ordem; cada etapa também pode ser rodada sozinha."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--sem-download", action="store_true", help="não acessa a internet; usa o que já está em data/raw")
    grupo.add_argument("--atualizar", action="store_true", help="baixa de novo o arquivo do ano corrente")
    argumentos = parser.parse_args()

    configurar_log()
    if argumentos.sem_download:
        logger.info("Etapa extract pulada (--sem-download)")
    else:
        extract.main(atualizar_ano_corrente=argumentos.atualizar)
    transform.main()
    eda.main()
    backtest.main()
    graficos.main()
    logger.info("Pipeline concluído")


if __name__ == "__main__":
    main()
