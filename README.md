# RAG didático em Python

O indexador divide os documentos de uma loja fictícia em trechos de até 15 palavras e usa o Voyage para gerar embeddings. A busca recupera os trechos mais próximos da pergunta por distância de cosseno no PostgreSQL com pgvector e envia o contexto ao Claude.

## Início rápido

Requer Python 3.11 ou superior, um PostgreSQL com pgvector e chaves do Voyage e do Claude. Para subir um banco local com Docker:

```sh
docker run -d --name rag-postgres -p 127.0.0.1:5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag pgvector/pgvector:pg16
```

Na raiz do projeto:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
cp .env.example .env
```

Preencha `VOYAGE_API_KEY` e `ANTHROPIC_API_KEY` no `.env`. Ajuste `DATABASE_URL` se usar outro banco. Variáveis já definidas no ambiente têm prioridade. O usuário do banco deve poder criar a extensão `vector` e a tabela `rag_chunks` na primeira indexação.

```sh
indexador
busca --debug "Quando chega meu produto?"
```

- `indexador --docs caminho/da/pasta` lê arquivos `.txt` e `.md` diretamente da pasta. A pasta representa todo o índice. Arquivos removidos ou vazios saem dele. Documentos novos ou com trechos alterados recebem novos embeddings. As alterações são gravadas em uma transação.
- `busca --top 3 "Minha pergunta"` recupera três trechos. O padrão é dois. Com `--debug`, o comando também mostra arquivo, posição, similaridade e texto dos trechos em stdout. Os logs vão para stderr.
- O projeto usa `voyage-4` com vetores de 1024 dimensões e `claude-sonnet-5-5`, os mesmos modelos da referência. A tabela é compatível com a versão Go.
