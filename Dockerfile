FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/download_model.py scripts/
COPY model/visualIndex.json model/
RUN python scripts/download_model.py
COPY api.py engine.py mcp_server.py ./
USER 1000
EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860", "--limit-concurrency", "16"]
