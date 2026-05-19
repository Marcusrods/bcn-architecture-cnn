"""Image scraper for the Barcelona architectural styles CNN assignment.

This script queries image search engines (Google + Bing, via `icrawler`) for each
of the four architectural style classes and downloads the results to
``data/raw/<class>/``. Duplicates are removed across crawlers using an MD5
content hash.

Usage
-----

    python scrape.py                       # scrape all 4 classes (default)
    python scrape.py --classes modernista  # scrape one class
    python scrape.py --per-class 150       # change target count per class

NOTE
-----------------

Scraping is noisy by design: expect irrelevant photos, logos, maps, interior
shots, and duplicates across classes. That's the point. Your next step after
running this script is to CURATE the new downloads using ``label_helper.py``.
Images you keep are moved from ``data/raw/<class>/`` to ``data/labeled/<class>/``
and become part of your training set, on top of the base already provided.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, List

from utils.dedup import dedup_within


# TODO (students)
#   The quality of your model is bounded by the quality of your queries. The
#   lists below are a starting point - review them, test them, and tweak them
#   to maximise signal and minimise junk (interiors, logos, cartoons, maps).
#   Feel free to add or remove entries. Keep each list to 3-5 queries.
# --------------------------------------------------------------------------- #
QUERIES: Dict[str, List[str]] = {
    "modernista": [
        "Casa Batlló facade Barcelona"
    ],
    "eixample": [
        "Barcelona Eixample chamfered corner building"
    ],
    "gothic_quarter": [
        "Barri Gòtic Barcelona narrow street"
    ],
    "olympic_modern": [
        "MACBA Barcelona museum exterior"
    ],
}

DEFAULT_PER_CLASS = 80
RAW_DIR = Path(__file__).parent / "data" / "raw"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


# --------------------------------------------------------------------------- #
# Scraping via icrawler
# --------------------------------------------------------------------------- #

def _make_crawler(engine: str, out_dir: Path):
    """Instantiate an icrawler crawler for the given engine."""
    from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

    out_dir.mkdir(parents=True, exist_ok=True)
    if engine == "google":
        return GoogleImageCrawler(
            storage={"root_dir": str(out_dir)},
            feeder_threads=1,
            parser_threads=1,
            downloader_threads=4,
        )
    if engine == "bing":
        return BingImageCrawler(
            storage={"root_dir": str(out_dir)},
            feeder_threads=1,
            parser_threads=1,
            downloader_threads=4,
        )
    raise ValueError(f"Unknown engine: {engine!r}")


def scrape_class(class_name: str, per_class: int) -> int:
    """Scrape ``per_class`` images total for ``class_name`` across engines.

    Images from each query are poured into the same folder. Duplicates are
    removed by MD5 afterwards. Images already present in the folder (from a
    previous run or from the instructor-provided base set) are preserved.
    """
    queries = QUERIES.get(class_name)
    if not queries:
        print(f"[WARN] No queries defined for class {class_name!r}. Skipping.")
        return 0

    out_dir = RAW_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)

    per_query = max(1, per_class // (len(queries) * 2))
    print(f"\n=== Scraping '{class_name}' "
          f"(target ~{per_class} new imgs, {per_query}/query/engine) ===")

    for query in queries:
        for engine in ("google", "bing"):
            print(f"  [{engine:6s}] {query!r}")
            try:
                crawler = _make_crawler(engine, out_dir)
                crawler.crawl(
                    keyword=query,
                    max_num=per_query,
                    min_size=(200, 200),
                    file_idx_offset="auto",
                )
            except Exception as exc:
                print(f"    ! {engine} crawler failed: {exc}")

    removed = dedup_within(out_dir)
    kept = count_images(out_dir)
    print(f"  -> deduplicated {removed} images, {kept} total in {out_dir}")
    return kept


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--classes", nargs="+", default=list(QUERIES.keys()),
        choices=list(QUERIES.keys()),
        help="Which classes to scrape (default: all 4).",
    )
    parser.add_argument(
        "--per-class", type=int, default=DEFAULT_PER_CLASS,
        help=f"Target number of NEW images to fetch per class "
             f"(default: {DEFAULT_PER_CLASS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import icrawler  # noqa: F401
    except ImportError:
        print(
            "[ERROR] icrawler is not installed. Install it with:\n"
            "  pip install icrawler\n"
        )
        sys.exit(1)

    summary: Dict[str, int] = {}
    for class_name in args.classes:
        summary[class_name] = scrape_class(class_name, args.per_class)

    print("\n=== Scraping summary (total images per class folder) ===")
    for name, n in summary.items():
        print(f"  {name:16s}: {n:4d} images")
    total = sum(summary.values())
    print(f"  {'TOTAL':16s}: {total:4d} images")
    print("\nNext step: run `python label_helper.py` to curate the new downloads.")


if __name__ == "__main__":
    main()
