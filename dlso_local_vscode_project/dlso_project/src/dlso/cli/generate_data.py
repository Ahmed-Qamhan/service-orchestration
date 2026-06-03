from __future__ import annotations

import argparse

from dlso.config import load_config
from dlso.data.generator import generate_synthetic_trace
from dlso.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    generate_synthetic_trace(config, args.out)
    print(f"Synthetic dataset written to {args.out}")


if __name__ == "__main__":
    main()
