#!/usr/bin/env python3
"""Extract source passage candidates into a Charaka remedy review queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from charaka_remedy_extraction import DEFAULT_OUTPUT, DEFAULT_PAGES, DEFAULT_REPORT, write_review_queue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = write_review_queue(args.pages, args.output, args.report)
    print(json.dumps({**report, "output": str(args.output), "report": str(args.report)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
