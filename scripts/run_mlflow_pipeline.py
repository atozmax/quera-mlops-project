from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mlflow_pipeline import Settings, register_and_smoke_test, train_and_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, log, register, and smoke-test the configured model."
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
    logged, training_summary = train_and_log(settings)
    registered, smoke_test = register_and_smoke_test(logged.run_id, settings)

    print(
        json.dumps(
            {
                "training": training_summary,
                "registration": asdict(registered),
                "smoke_test": smoke_test,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
