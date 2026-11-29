import logging
from collections.abc import Callable
from time import perf_counter
from typing import TextIO

from .banco import IndicePostgres

logger = logging.getLogger(__name__)


def responder(
    pergunta: str,
    top: int,
    indice: IndicePostgres,
    embedding_consulta: Callable[[str], list[float]],
    gerar_resposta: Callable[[str, list[str]], str],
    *,
    debug: TextIO | None = None,
) -> str:
    inicio = perf_counter()
    logger.info("busca iniciada (top=%d)", top)
    resultados = indice.buscar(embedding_consulta(pergunta), top)
    if not resultados:
        logger.info("busca concluída sem chunks em %.2fs", perf_counter() - inicio)
        return "Não sei."

    if debug is not None:
        for resultado in resultados:
            print(
                f"{resultado.documento}, chunk {resultado.posicao}, "
                f"similaridade {resultado.similaridade:.3f}\n{resultado.texto}\n",
                file=debug,
            )

    logger.info("gerando resposta com %d chunks", len(resultados))
    resposta = gerar_resposta(pergunta, [resultado.texto for resultado in resultados])
    logger.info("busca concluída em %.2fs", perf_counter() - inicio)
    return resposta
