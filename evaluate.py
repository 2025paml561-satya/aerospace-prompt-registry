"""Entry point: `python evaluate.py --model <name|all> --prompt <id|all> --prompt-version <semver>` (see eval/evaluate.py)."""
import sys

from eval.evaluate import main

if __name__ == "__main__":
    sys.exit(main())
