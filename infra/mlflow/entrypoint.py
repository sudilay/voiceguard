"""Wait for MinIO, ensure required S3 buckets exist, then start MLflow server."""
import os
import sys
import time
import urllib.request

import boto3
from botocore.exceptions import ClientError

ENDPOINT = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
BUCKETS = ["voiceguard-dvc", "mlflow-artifacts"]


def wait_for_minio(timeout: int = 60) -> None:
    url = f"{ENDPOINT}/minio/health/ready"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"MinIO not ready at {url} after {timeout}s")


def ensure_buckets() -> None:
    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )
    for bucket in BUCKETS:
        try:
            s3.head_bucket(Bucket=bucket)
        except ClientError:
            s3.create_bucket(Bucket=bucket)
            print(f"Created MinIO bucket: {bucket}", flush=True)


def main() -> None:
    wait_for_minio()
    ensure_buckets()
    cmd = [
        "mlflow",
        "server",
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
        "--backend-store-uri",
        "sqlite:////mlflow/mlflow.db",
        "--serve-artifacts",
        "--artifacts-destination",
        "s3://mlflow-artifacts",
    ]
    os.execvp("mlflow", cmd)


if __name__ == "__main__":
    main()
