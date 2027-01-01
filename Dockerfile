FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 AI_PROJECTS_CACHE=/opt/models
RUN useradd --create-home --uid 1000 app

WORKDIR /src
COPY . .
# The vision models are fetched while building, so the running container needs no internet access.
RUN pip install . && cd / && python -m vision.models && rm -rf /src

USER app
WORKDIR /home/app
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD python -c "import os, urllib.request as r; r.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=4)"
CMD ["ai-studio"]
