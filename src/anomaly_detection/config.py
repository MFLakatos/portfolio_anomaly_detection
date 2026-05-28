"""
config.py — Central configuration loaded from environment / .env
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # MLflow
    mlflow_tracking_uri:  str  = field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow_experiment:    str  = field(default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "anomaly_detection"))

    # MinIO / S3
    minio_endpoint:       str  = field(default_factory=lambda: os.getenv("MINIO_ENDPOINT", "http://localhost:9000"))
    minio_bucket:         str  = field(default_factory=lambda: os.getenv("MINIO_BUCKET", "mlflow-artifacts"))
    aws_access_key_id:    str  = field(default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"))
    aws_secret_access_key:str  = field(default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"))

    # Data
    data_dir:             str  = field(default_factory=lambda: os.getenv("DATA_DIR", "./data"))
    dataset:              str  = field(default_factory=lambda: os.getenv("DATASET", "kddcup99"))
    csv_path:             str  = field(default_factory=lambda: os.getenv("CSV_PATH", "./data/raw/custom.csv"))

    # Model
    contamination:        float = field(default_factory=lambda: float(os.getenv("CONTAMINATION", "0.1")))
    random_seed:          int   = field(default_factory=lambda: int(os.getenv("RANDOM_SEED", "42")))

    def __post_init__(self):
        # Propagate S3 credentials into environment so MLflow picks them up
        os.environ.setdefault("AWS_ACCESS_KEY_ID",      self.aws_access_key_id)
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY",  self.aws_secret_access_key)
        os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", self.minio_endpoint)


# Singleton instance
cfg = Config()
