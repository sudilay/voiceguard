# Drift job (voiceguard.monitoring.drift_job): reads the prediction log, writes drift windows and alarms.
# No audio model in this image: the job only reads what the service logged.
# Build from the REPO ROOT:  docker build -f monitoring/drift/Dockerfile -t voiceguard-drift .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODELS_ROOT=/app/models
WORKDIR /app
COPY monitoring/drift/requirements.txt monitoring/drift/requirements.txt
RUN pip install --no-cache-dir -r monitoring/drift/requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .
COPY models ./models
CMD ["python", "-m", "voiceguard.monitoring.drift_job"]
