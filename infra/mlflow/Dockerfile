FROM python:3.12-slim

RUN pip install --no-cache-dir mlflow boto3

COPY entrypoint.py /usr/local/bin/entrypoint.py
ENTRYPOINT ["python", "/usr/local/bin/entrypoint.py"]
