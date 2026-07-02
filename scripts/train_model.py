from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mlflow_pipeline import Settings, train_and_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the configured XGBoost model and log one MLflow run."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the versioned YAML model configuration.",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to the environment file containing service credentials.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_files(
        config_path=args.config,
        env_path=args.env_file,
    )
    logged, summary = train_and_log(settings)
    print(json.dumps(summary, indent=2))
    print(f"\nMLflow run_id: {logged.run_id}")
    print(f"Run metadata: {settings.run_metadata_path}")


if __name__ == "__main__":
    main()
