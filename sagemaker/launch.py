"""Run the training on AWS SageMaker (managed PyTorch container, GPU, spot instances).

    aws s3 sync data/synthetic s3://<bucket>/thermal/synthetic        # upload the dataset once
    python sagemaker/launch.py --bucket <bucket> --role arn:aws:iam::<account>:role/SageMakerRole

SageMaker copies s3://<bucket>/thermal/synthetic into the container, runs
`python -m thermal.train` (the same code as locally), then uploads the model folder
(model.pt, metrics.json, confusion_matrix.png...) to S3 as model.tar.gz.
"""

import argparse

from sagemaker.core import image_uris
from sagemaker.core.helper.session_helper import Session
from sagemaker.train.configs import Compute, InputData, SourceCode, StoppingCondition
from sagemaker.train.model_trainer import ModelTrainer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--role", required=True, help="IAM role SageMaker assumes (S3 read/write)")
    p.add_argument("--region", default="eu-west-3")  # Paris
    p.add_argument("--instance-type", default="ml.g4dn.xlarge")  # 1x NVIDIA T4
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--spot", action="store_true", help="managed spot training (~70 %% cheaper)")
    p.add_argument("--no-wait", action="store_true")
    a = p.parse_args()

    image = image_uris.retrieve(
        "pytorch", a.region, version="2.8", py_version="py312", instance_type=a.instance_type, image_scope="training"
    )
    trainer = ModelTrainer(
        sagemaker_session=Session(),
        role=a.role,
        base_job_name="thermal-cnn",
        training_image=image,
        source_code=SourceCode(
            source_dir=".",
            requirements="sagemaker/requirements.txt",
            command=f"PYTHONPATH=src python -m thermal.train --epochs {a.epochs}",
            ignore_patterns=[".git", "data", "runs", ".venv", "__pycache__", "docs"],
        ),
        compute=Compute(
            instance_type=a.instance_type,
            instance_count=1,
            volume_size_in_gb=30,
            enable_managed_spot_training=a.spot,
        ),
        stopping_condition=StoppingCondition(
            max_runtime_in_seconds=3600, max_wait_time_in_seconds=7200 if a.spot else None
        ),
        environment={"SM_CHANNEL_TRAINING": "/opt/ml/input/data/training", "SM_MODEL_DIR": "/opt/ml/model"},
    )
    trainer.train(
        input_data_config=[InputData(channel_name="training", data_source=f"s3://{a.bucket}/thermal/synthetic")],
        wait=not a.no_wait,
    )


if __name__ == "__main__":
    main()
