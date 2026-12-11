"""Run DeepSketcher on an image or text prompt."""

from deepsketcher import DEFAULT_MODEL, DeepSketcher, final_answer
from deepsketcher.cli import main

__all__ = ["DEFAULT_MODEL", "DeepSketcher", "final_answer", "main"]


if __name__ == "__main__":
    main()
