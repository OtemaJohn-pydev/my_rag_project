FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app

# Install dependencies first so this layer is cached
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Download the free embedding model while building, not on the first question
RUN .venv/bin/python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])"

COPY main.py ./
COPY .streamlit ./.streamlit

EXPOSE 8501

CMD ["sh", "-c", ".venv/bin/streamlit run main.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]