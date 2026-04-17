from __future__ import annotations

import argparse
import json

from taac_framework import load_experiment_config, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="TAAC2026 lightweight training entrypoint")
    parser.add_argument(
        "--config",
        default="configs/local_item_prior_label1.json",
        help="Path to experiment config JSON",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    metadata = run_experiment(config)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
