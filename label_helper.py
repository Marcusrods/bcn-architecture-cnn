"""Keyboard-driven manual curation tool for candidate images.

Walks through the images in ``data/raw/<class>/`` one by one and lets you
decide, per image:

    k / right-arrow : KEEP   -> move to data/labeled/<class>/
    d / left-arrow  : DELETE -> remove from disk
    s / space       : SKIP   -> leave in data/raw/ for later
    q / escape      : QUIT

Usage
-----

    python label_helper.py                       # walk all classes
    python label_helper.py --classes modernista  # only one class

"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

try:
    import matplotlib.pyplot as plt
    from PIL import Image
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}. Install with `pip install matplotlib Pillow`.")

from utils.dedup import IMG_EXTS, dedup_against_reference, dedup_within

RAW_DIR = Path(__file__).parent / "data" / "raw"
LABELED_DIR = Path(__file__).parent / "data" / "labeled"

CLASSES = ("modernista", "eixample", "gothic_quarter", "olympic_modern")


class LabelSession:
    """State machine for one pass over a class folder."""

    def __init__(self, class_name: str, paths: List[Path]):
        self.class_name = class_name
        self.paths = paths
        self.idx = 0
        self.kept = 0
        self.deleted = 0
        self.skipped = 0
        self.quit = False

        self.dst_dir = LABELED_DIR / class_name
        self.dst_dir.mkdir(parents=True, exist_ok=True)

        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def run(self) -> None:
        if not self.paths:
            print(f"[{self.class_name}] no images to review.")
            return
        self._show_current()
        plt.show()

    def _show_current(self) -> None:
        if self.idx >= len(self.paths):
            self._finish()
            return

        path = self.paths[self.idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:
            print(f"  [skip] could not open {path.name}: {exc}")
            self.idx += 1
            self._show_current()
            return

        self.ax.clear()
        self.ax.imshow(img)
        self.ax.set_axis_off()
        self.ax.set_title(
            f"[{self.class_name}]  {self.idx + 1}/{len(self.paths)}   "
            f"{path.name}\n"
            f"k=keep   d=delete   s=skip   q=quit   |   "
            f"kept={self.kept} deleted={self.deleted} skipped={self.skipped}",
            fontsize=10,
        )
        self.fig.canvas.draw_idle()

    def _on_key(self, event) -> None:
        key = (event.key or "").lower()
        path = self.paths[self.idx] if self.idx < len(self.paths) else None

        if key in ("k", "right"):
            self._keep(path)
        elif key in ("d", "left", "backspace"):
            self._delete(path)
        elif key in ("s", " "):
            self._skip(path)
        elif key in ("q", "escape"):
            self._finish()
            return
        else:
            return

        self.idx += 1
        self._show_current()

    def _keep(self, path: Path) -> None:
        if path is None:
            return
        dst = self.dst_dir / path.name
        try:
            shutil.move(str(path), str(dst))
            self.kept += 1
        except Exception as exc:
            print(f"  [keep failed] {path.name}: {exc}")

    def _delete(self, path: Path) -> None:
        if path is None:
            return
        try:
            path.unlink()
            self.deleted += 1
        except Exception as exc:
            print(f"  [delete failed] {path.name}: {exc}")

    def _skip(self, path: Path) -> None:
        if path is None:
            return
        self.skipped += 1

    def _finish(self) -> None:
        self.quit = True
        print(
            f"[{self.class_name}] done: "
            f"kept={self.kept}  deleted={self.deleted}  skipped={self.skipped}"
        )
        plt.close(self.fig)


def gather_images(class_name: str) -> List[Path]:
    folder = RAW_DIR / class_name
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES),
        help="Which class folders to walk through.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(
        "Controls:\n"
        "  k / right  -> KEEP   (move to data/labeled/<class>/)\n"
        "  d / left   -> DELETE (remove from disk)\n"
        "  s / space  -> SKIP   (leave in data/raw/)\n"
        "  q / escape -> QUIT\n"
    )

    total_kept = 0
    for class_name in args.classes:
        raw_dir = RAW_DIR / class_name
        labeled_dir = LABELED_DIR / class_name

        intra = dedup_within(raw_dir)
        cross = dedup_against_reference(raw_dir, labeled_dir)
        if intra or cross:
            print(
                f"[{class_name}] dedup: -{intra} intra-raw, "
                f"-{cross} already in data/labeled/"
            )

        paths = gather_images(class_name)
        print(f"\n--- {class_name}: {len(paths)} raw images ---")
        session = LabelSession(class_name, paths)
        session.run()
        total_kept += session.kept
        if session.quit and session.idx < len(paths):
            break

    print(f"\nTotal kept across classes: {total_kept}")


if __name__ == "__main__":
    main()
