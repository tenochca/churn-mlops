FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv

# Spaces run containers as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app
RUN chown user:user /app
USER user

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    CHURN_MODEL_URI=/app/models/churn_model \
    API_URL=http://127.0.0.1:8000

COPY --chown=user pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --group ui --no-install-project

COPY --chown=user src/ ./src/
COPY --chown=user app/ ./app/
COPY --chown=user models/churn_model ./models/churn_model
COPY --chown=user start.sh ./start.sh
RUN uv sync --frozen --no-dev --group ui && chmod +x start.sh

EXPOSE 7860
CMD ["./start.sh"]
