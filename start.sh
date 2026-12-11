#!/bin/sh
uvicorn churn_mlops.api:app --host 127.0.0.1 --port 8000 &
exec python app/gradio_app.py
