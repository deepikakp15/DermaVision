#!/usr/bin/env python3
"""Build DermaVision's local recommendation passage index from reviewed JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from recommendation_rag import DEFAULT_INDEX, build_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/ayurvedic_sources/corpus.jsonl"),
        help="Reviewed source passages in the documented JSONL schema.",
    )
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--embedding-model", default=None)
    args = parser.parse_args()
    count = build_index(
        args.corpus,
        args.index,
        model_name=args.embedding_model,
    )
    print(f"Indexed {count} passage chunks to {args.index}.")
    if count == 0:
        print("No recommendations will be available until reviewed source passages are added.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
