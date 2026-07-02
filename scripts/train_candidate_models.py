from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mlflow_pipeline import Settings, train_candidate_models_and_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and log both project candidates on the same split: Random "
            "Forest baseline and XGBoost deployment candidate."
        )
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--env-file", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_files(
        config_path=args.config,
        env_path=args.env_file,
    )
    summary = train_candidate_models_and_log(settings)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
