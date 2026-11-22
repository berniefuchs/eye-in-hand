#!/usr/bin/env python3
"""Generate an AprilTag (tag36h11) image to show on a screen or print.

    python scripts/make_tag.py --id 7 --px 700 --out data/tag36h11_7.png

Open the PNG full-screen (or print it), measure the edge of the OUTER BLACK SQUARE
with a ruler, and put that length in metres into configs/default.yaml -> tags.size_m
(or pass --tag-size to the camera scripts). The white border around the tag is part
of the detection quiet zone; keep it visible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def make_tag(tag_id: int, px: int, border_px: int) -> np.ndarray:
    import cv2

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(d, tag_id, px)          # px = outer black square edge
    canvas = np.full((px + 2 * border_px, px + 2 * border_px), 255, np.uint8)
    canvas[border_px:border_px + px, border_px:border_px + px] = tag
    cv2.putText(canvas, f"tag36h11 id {tag_id}  black square = {px}px", (10, canvas.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
    return canvas


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", type=int, default=7)
    p.add_argument("--px", type=int, default=700, help="edge of the outer black square in pixels")
    p.add_argument("--border", type=int, default=120, help="white border in pixels")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    import cv2

    img = make_tag(args.id, args.px, args.border)
    out = Path(args.out) if args.out else Path(f"data/tag36h11_{args.id}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"wrote {out} ({img.shape[1]}x{img.shape[0]} px). Show it full-screen, measure the black square's edge, "
          f"set tags.size_m in configs/default.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
