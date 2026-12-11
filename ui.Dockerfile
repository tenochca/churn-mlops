FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src

WORKDIR /app

# Only the "ui" dependency group, not the project's own dependencies
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --only-group ui --no-install-project

COPY src/churn_mlops/__init__.py src/churn_mlops/schema.py ./src/churn_mlops/
COPY app/ ./app/

EXPOSE 7860
CMD ["python", "app/gradio_app.py"]
