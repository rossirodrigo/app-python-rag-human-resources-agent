#!/usr/bin/env python
"""Ingest documents into the Chroma vector store.

Usage:
    python scripts/ingest.py data/raw/mydoc.pdf
    python scripts/ingest.py --dir data/raw
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ingest_metadata import add_metadata_to_chunks
from rag.config import settings
from rag.loaders import load_path, split_documents
from rag.vectorstore import upsert_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="Path to a single file to ingest")
    parser.add_argument(
        "--dir",
        default=None,
        help=f"Directory to ingest (defaults to {settings.data_raw_dir})",
    )
    args = parser.parse_args()

    if not args.path and not args.dir:
        parser.error("Provide a file path or --dir")

    target = args.dir or args.path
    print(f"Loading documents from {target} ...")
    documents = load_path(target)
    if not documents:
        print("No supported documents found.")
        return

    print(f"Loaded {len(documents)} document(s). Splitting into chunks ...")
    chunks = split_documents(documents)
    chunks = add_metadata_to_chunks(chunks)
    print(f"Upserting {len(chunks)} chunk(s) into '{settings.collection_name}' ...")
    count = upsert_documents(chunks)
    print(f"Done. Stored {count} chunk(s) in {settings.chroma_persist_dir}.")


if __name__ == "__main__":
    main()
