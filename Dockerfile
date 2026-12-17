FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_RETRIES=10 \
    PIP_DEFAULT_TIMEOUT=60

# Same id as the usual first user on the host, so files written to the
# mounted config/ and reports/ folders stay owned by that user.
ARG APP_UID=1000
RUN useradd --create-home --uid ${APP_UID} app

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install .

# The embedding model is baked in, so the container never downloads it.
ENV EMBED_MODEL=BAAI/bge-small-en-v1.5 \
    EMBED_CACHE_PATH=/opt/embed
RUN python -c "from pathlib import Path; from planner.docs.embed import FastEmbedder; FastEmbedder('$EMBED_MODEL', Path('$EMBED_CACHE_PATH'))" \
    && chmod -R a+rX /opt/embed
ENV HF_HUB_OFFLINE=1

# The documents and the index built from them are baked in too, so a container
# is ready to answer a few seconds after it starts.
COPY data/raw ./data/raw
COPY config ./config
RUN ingest

COPY prompts ./prompts
COPY eval ./eval
COPY scripts/start.sh ./scripts/start.sh
# Volumes mounted here start with these owners.
RUN mkdir -p data/state reports \
    && chown -R app:app data reports config

USER app
ENV HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000
CMD ["scripts/start.sh"]
