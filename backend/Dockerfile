FROM python:3.12-slim AS dependencies
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python - <<'PY'
import pathlib
import shutil
import tarfile
import time
import urllib.request
cache = pathlib.Path('/root/.cache/chroma/onnx_models/all-MiniLM-L6-v2')
cache.mkdir(parents=True)
archive = cache / 'onnx.tar.gz'
for attempt in range(4):
    try:
        with urllib.request.urlopen('https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz', timeout=120) as response, archive.open('wb') as target:
            shutil.copyfileobj(response, target)
        break
    except OSError:
        if attempt == 3:
            raise
        time.sleep(2)
with tarfile.open(archive) as package:
    package.extractall(cache, filter='data')
archive.unlink()
PY

FROM python:3.12-slim AS production
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
RUN useradd --create-home --uid 1000 shopmind
COPY --from=dependencies /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=dependencies /usr/local/bin /usr/local/bin
COPY --from=dependencies --chown=shopmind:shopmind /root/.cache/chroma /home/shopmind/.cache/chroma
COPY --chown=shopmind:shopmind backend/app ./app
COPY --chown=shopmind:shopmind backend/knowledge ./knowledge
COPY --chown=shopmind:shopmind backend/skills ./skills
COPY --chown=shopmind:shopmind config/mcp_servers.json ./config/mcp_servers.json
RUN mkdir -p /app/data /app/logs && chown shopmind:shopmind /app/data /app/logs
USER shopmind
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
