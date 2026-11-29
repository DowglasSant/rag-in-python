import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from psycopg import Connection

BLOQUEAR_INDEXACAO = "SELECT pg_advisory_xact_lock(1380009795)"


@dataclass(frozen=True)
class Chunk:
    documento: str
    posicao: int
    texto: str
    vetor: list[float]


@dataclass(frozen=True)
class Resultado:
    documento: str
    posicao: int
    texto: str
    similaridade: float


class IndicePostgres:
    def __init__(self, conexao: Connection) -> None:
        self.conexao = conexao

    def preparar(self) -> None:
        with self.conexao.transaction(), self.conexao.cursor() as cursor:
            cursor.execute(BLOQUEAR_INDEXACAO)
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    documento text NOT NULL,
                    posicao integer NOT NULL,
                    texto text NOT NULL,
                    embedding vector(1024) NOT NULL,
                    PRIMARY KEY (documento, posicao)
                )
            """)

    def listar_textos(self) -> dict[str, list[str]]:
        textos: defaultdict[str, list[str]] = defaultdict(list)
        with self.conexao.execute(
            "SELECT documento, texto FROM rag_chunks ORDER BY documento, posicao"
        ) as cursor:
            for documento, texto in cursor:
                textos[documento].append(texto)
        return dict(textos)

    def aplicar(
        self, anterior: dict[str, list[str]], remover: set[str], chunks: Sequence[Chunk]
    ) -> None:
        with self.conexao.transaction(), self.conexao.cursor() as cursor:
            cursor.execute(BLOQUEAR_INDEXACAO)
            if self.listar_textos() != anterior:
                raise RuntimeError("outro indexador alterou o índice durante a carga, execute novamente")
            if remover:
                cursor.execute("DELETE FROM rag_chunks WHERE documento = ANY(%s)", (sorted(remover),))
            if chunks:
                cursor.executemany(
                    """
                    INSERT INTO rag_chunks (documento, posicao, texto, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (
                        (chunk.documento, chunk.posicao, chunk.texto, json.dumps(chunk.vetor, allow_nan=False))
                        for chunk in chunks
                    ),
                )

    def buscar(self, embedding: Sequence[float], top: int) -> list[Resultado]:
        vetor = json.dumps(embedding, allow_nan=False)
        with self.conexao.execute(
            """
            SELECT documento, posicao, texto, 1 - (embedding <=> %(vetor)s::vector)
            FROM rag_chunks
            ORDER BY embedding <=> %(vetor)s::vector, documento, posicao
            LIMIT %(top)s
            """,
            {"vetor": vetor, "top": top},
        ) as cursor:
            return [Resultado(*linha) for linha in cursor]
