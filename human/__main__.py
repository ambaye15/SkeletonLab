"""Draw a synthetic session with optional separate simulations per bout."""

import argparse
import json
from pathlib import Path

from .model import TASKS, load_model, schedule
from .simulate import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--first", choices=TASKS)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulate", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    events = schedule(
        args.n, args.seed, args.first, load_model(args.prior) if args.prior else None
    )
    args.path.parent.mkdir(parents=True, exist_ok=True)
    with args.path.open("x") as f:
        json.dump(events, f, indent=2)
    print(f"{len(events)} synthetic bouts written to {args.path}")
    if args.simulate:
        result = simulate(events, args.simulate)
        print(
            f"Mechanics passed for {sum(row['passed'] for row in result)}/{len(result)} trials"
        )
        if not all(row["passed"] for row in result):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
