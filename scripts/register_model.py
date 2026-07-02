from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mlflow_pipeline import (
    Settings,
    read_run_id,
    register_and_smoke_test,
    register_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register a logged XGBoost model and its matching preprocessor."
    )
    parser.add_argument(
        "--run-id",
        default="",
        help="MLflow run id. If omitted, the latest local training metadata is used.",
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
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Register components without loading them back for a prediction smoke test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_files(
        config_path=args.config,
        env_path=args.env_file,
    )
    run_id = args.run_id.strip() or read_run_id(settings.run_metadata_path)

    if args.skip_smoke_test:
        registered = register_run(run_id, settings)
        payload = {"registered": asdict(registered), "smoke_test": None}
    else:
        registered, smoke_test = register_and_smoke_test(run_id, settings)
        payload = {
            "registered": asdict(registered),
            "smoke_test": smoke_test,
        }

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
