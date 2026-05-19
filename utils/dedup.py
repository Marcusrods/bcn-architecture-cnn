"""Byte-identical image deduplication helpers (MD5 based).

Two primitives:

* :func:`dedup_within` - remove duplicate files inside a single folder
  (the candidate itself is kept, later duplicates are deleted).
* :func:`dedup_against_reference` - remove files from ``candidates/`` whose
  MD5 already exists in ``reference/`` (files in ``reference/`` are never
  touched).

Both operate silently and return how many files they deleted. MD5 catches
byte-identical re-downloads; it does NOT catch re-compressions, resizes,
or crops of the same underlying photo (a perceptual hash like
``imagehash.phash`` would be needed for that).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Set

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def md5_of_file(path: Path, chunk_size: int = 65536) -> str:
    """Return the hexadecimal MD5 digest of a file's contents."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_paths(folder: Path) -> List[Path]:
    """List image files in ``folder``, skipping hidden files and non-images."""
    if not folder.exists():
        return []
    return [
        p for p in folder.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in IMG_EXTS
    ]


def dedup_within(folder: Path) -> int:
    """Remove byte-identical duplicates inside a single folder.

    The first file seen (in sorted order) wins; every subsequent file with
    the same MD5 is deleted. Returns the number of files deleted.
    """
    seen: Dict[str, Path] = {}
    removed = 0
    for path in sorted(_image_paths(folder)):
        try:
            digest = md5_of_file(path)
        except OSError:
            continue
        if digest in seen:
            path.unlink(missing_ok=True)
            removed += 1
        else:
            seen[digest] = path
    return removed


def dedup_against_reference(candidates: Path, reference: Path) -> int:
    """Delete files in ``candidates`` whose MD5 already appears in ``reference``.

    Files inside ``reference`` are never modified. Returns the number of files
    deleted from ``candidates``.
    """
    ref_hashes: Set[str] = set()
    for p in _image_paths(reference):
        try:
            ref_hashes.add(md5_of_file(p))
        except OSError:
            continue
    if not ref_hashes:
        return 0

    removed = 0
    for path in sorted(_image_paths(candidates)):
        try:
            digest = md5_of_file(path)
        except OSError:
            continue
        if digest in ref_hashes:
            path.unlink(missing_ok=True)
            removed += 1
    return removed
