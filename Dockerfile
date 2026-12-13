FROM python:3.13-slim
RUN useradd --create-home --uid 10001 agent
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent/ agent/
COPY api/ api/
COPY data/ data/
USER agent
ENV AGENT_MODEL=scripted TRACE_PATH=/tmp/traces.jsonl
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
