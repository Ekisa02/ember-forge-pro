from __future__ import annotations

import argparse
from ember_forge.config import load_config
from ember_forge.training.pipeline import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = train(cfg)
    print(res)


if __name__ == "__main__":
    main()
