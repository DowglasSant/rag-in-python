import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from time import perf_counter

from .banco import Chunk, IndicePostgres

logger = logging.getLogger(__name__)
MAX_PALAVRAS = 15


def dividir_em_chunks(texto: str) -> Iterator[str]:
    atual = []
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    for paragrafo in texto.split("\n\n"):
        palavras = paragrafo.split()
        if atual and len(atual) + len(palavras) > MAX_PALAVRAS:
            yield " ".join(atual)
            atual.clear()

        completas = len(palavras) // MAX_PALAVRAS * MAX_PALAVRAS
        for inicio in range(0, completas, MAX_PALAVRAS):
            yield " ".join(palavras[inicio : inicio + MAX_PALAVRAS])
        atual.extend(palavras[completas:])

    if atual:
        yield " ".join(atual)


def indexar(
    pasta: Path, indice: IndicePostgres, embedding_documento: Callable[[str], list[float]]
) -> int:
    inicio = perf_counter()
    logger.info("indexação iniciada")
    arquivos = sorted(pasta.iterdir())
    indice.preparar()
    anterior = indice.listar_textos()
    atuais = {}
    for arquivo in arquivos:
        if not arquivo.name.endswith((".txt", ".md")) or arquivo.is_symlink() or not arquivo.is_file():
            continue
        trechos = list(dividir_em_chunks(arquivo.read_text(encoding="utf-8", errors="replace")))
        if trechos:
            atuais[arquivo.name] = trechos

    alterados = {nome: trechos for nome, trechos in atuais.items() if anterior.get(nome) != trechos}
    excluidos = anterior.keys() - atuais.keys()
    remover = excluidos | (anterior.keys() & alterados.keys())
    chunks = []
    for nome, trechos in alterados.items():
        logger.info("gerando embeddings de %s (%d chunks)", nome, len(trechos))
        for posicao, texto in enumerate(trechos, start=1):
            try:
                vetor = embedding_documento(texto)
            except RuntimeError as erro:
                raise RuntimeError(f"{nome}, chunk {posicao}: {erro}") from erro
            chunks.append(Chunk(nome, posicao, texto, vetor))

    if remover or chunks:
        indice.aplicar(anterior, remover, chunks)

    logger.info(
        "indexação concluída em %.2fs (%d alterados, %d inalterados, %d excluídos)",
        perf_counter() - inicio,
        len(alterados),
        len(atuais) - len(alterados),
        len(excluidos),
    )
    return len(chunks)
