"""Build the BM25 index once and save it, so every agent can load it.

Usage (from the repo root):
    # Real corpus: the HotpotQA Wikipedia intro paragraphs (.tar.bz2 or its unpacked folder)
    python3 -m scripts.build_bm25_index --wiki data/enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2
    # (or the uncompressed Hugging Face copy: --wiki data/enwiki-...-abstracts.tsv)

    # Quick test on a slice of it
    python3 -m scripts.build_bm25_index --wiki data/enwiki-...-abstracts.tar.bz2 --max-docs 100000

    # Tiny test corpus from the dev file's own paragraphs (pipeline check only)
    python3 -m scripts.build_bm25_index --from-dataset
"""

import argparse
import time
from pathlib import Path

from src.core import Settings
from src.hotpotqa import HotpotQADataset
from src.retrieval import BM25Index, iter_dataset_paragraphs, iter_wikipedia


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wiki", type=Path, help="Wikipedia dump (.tar.bz2 or unpacked folder)")
    source.add_argument("--from-dataset", action="store_true", help="index the dataset's own paragraphs")
    parser.add_argument("--max-docs", type=int, default=None, help="only index the first N paragraphs")
    parser.add_argument("--out", type=Path, default=Path("data/bm25_index"), help="output folder")
    args = parser.parse_args()

    start = time.time()
    if args.wiki:
        paragraphs = iter_wikipedia(args.wiki, max_docs=args.max_docs)
    else:
        paragraphs = iter_dataset_paragraphs(HotpotQADataset(Settings().DATASET_PATH))

    index = BM25Index.build(paragraphs, args.out)
    print(f"Indexed {len(index):,} paragraphs in {time.time() - start:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
