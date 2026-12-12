# Stage 1: build the dashboard
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: engine + API, serving the built dashboard
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY engine/ engine/
RUN pip install .
COPY scripts/ scripts/
COPY data/derived/*.json data/derived/
COPY --from=web /web/dist web/dist
ENV PCOS_TWIN_DATA=/app/data/derived PCOS_TWIN_JOBS=/app/data/jobs.sqlite
EXPOSE 8000
CMD ["uvicorn", "pcos_twin.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
