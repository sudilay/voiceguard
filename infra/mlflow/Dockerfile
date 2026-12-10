FROM python:3.12-slim

# Pinned: docker-compose.yml's MLFLOW_* settings were tested on these versions
RUN pip install --no-cache-dir mlflow==3.18.1 boto3==1.44.21

COPY entrypoint.py /usr/local/bin/entrypoint.py
ENTRYPOINT ["python", "/usr/local/bin/entrypoint.py"]
