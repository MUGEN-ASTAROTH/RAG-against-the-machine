import sys
import fire

from src.cli import RAGCLI
from src.utils.exceptions import RAGError


if __name__ == "__main__":
    try:
        fire.Fire(RAGCLI)
    except RAGError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
