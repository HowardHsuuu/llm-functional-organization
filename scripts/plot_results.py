#!/usr/bin/env python3
from __future__ import annotations

from brainlike_eval.cli import main


if __name__ == "__main__":
    main(["plot", *(__import__("sys").argv[1:])])
