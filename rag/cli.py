import argparse
import logging
import os
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from .banco import IndicePostgres
from .busca import responder
from .indexacao import indexar
from .provedores import gerar_embedding, gerar_resposta


def _executar(acao: Callable[[IndicePostgres], str], chaves: tuple[str, ...]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        load_dotenv(Path(".env"))
        faltando = [nome for nome in ("DATABASE_URL", *chaves) if not os.getenv(nome)]
        if faltando:
            raise RuntimeError(f"defina {', '.join(faltando)}")
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conexao:
            saida = acao(IndicePostgres(conexao))
    except (OSError, ValueError, RuntimeError, psycopg.Error) as erro:
        logging.error("%s", erro)
        return 1
    print(saida)
    return 0


def indexador(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Indexa os documentos da loja.")
    parser.add_argument("--docs", type=Path, default=Path("documentos"), help="pasta com arquivos .txt e .md")
    args = parser.parse_args(argv)

    def executar(indice: IndicePostgres) -> str:
        embedding = partial(gerar_embedding, chave=os.environ["VOYAGE_API_KEY"], tipo="document")
        total = indexar(args.docs, indice, embedding)
        return f"{total} chunks indexados."

    return _executar(executar, ("VOYAGE_API_KEY",))


def busca(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Responde uma pergunta sobre a loja.")
    parser.add_argument("--top", type=int, default=2, help="quantidade de chunks recuperados")
    parser.add_argument("--debug", action="store_true", help="mostra os chunks recuperados")
    parser.add_argument("pergunta", nargs="+")
    args = parser.parse_args(argv)
    pergunta = " ".join(args.pergunta).strip()
    if not pergunta or args.top < 1:
        parser.error("informe uma pergunta e use --top com valor maior que zero")

    def executar(indice: IndicePostgres) -> str:
        embedding = partial(gerar_embedding, chave=os.environ["VOYAGE_API_KEY"], tipo="query")
        claude = partial(gerar_resposta, chave=os.environ["ANTHROPIC_API_KEY"])
        return responder(pergunta, args.top, indice, embedding, claude, debug=sys.stdout if args.debug else None)

    return _executar(executar, ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY"))
