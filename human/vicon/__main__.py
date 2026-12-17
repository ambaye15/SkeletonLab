"""Generate an audited Vicon-informed reduced-range shoulder raise."""

import argparse
import json
from pathlib import Path

from .profile import load
from .robot import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    stats = simulate(args.seed, args.folder, load(args.prior) if args.prior else None)
    print(json.dumps(stats, indent=2))
    if not stats["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
