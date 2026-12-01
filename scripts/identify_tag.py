#!/usr/bin/env python3
"""Identify an AprilTag of unknown family in an image: runs the detector for every family it knows.

    python scripts/identify_tag.py data/cam_<ts>/cam_frame_000300.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FAMILIES = ["tag36h11", "tag25h9", "tag16h5", "tagStandard41h12", "tagCircle21h7", "tagCustom48h12", "tagStandard52h13", "tagCircle49h12"]   # slow families last


def main() -> int:
    import cv2
    from pupil_apriltags import Detector

    img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("cannot read", sys.argv[1]); return 1
    found = False
    for fam in FAMILIES:
        try:
            dets = Detector(families=fam, nthreads=4, quad_decimate=2.0).detect(img)
        except Exception as e:
            print(f"{fam:18s} error: {e}"); continue
        good = [d for d in dets if d.hamming == 0 and d.decision_margin > 30]
        if good:
            found = True
            for d in good:
                edge = float(np.mean(np.linalg.norm(d.corners - np.roll(d.corners, -1, axis=0), axis=1)))
                print(f"{fam:18s} id {d.tag_id:4d}  margin {d.decision_margin:6.1f}  edge {edge:6.1f} px  centre {np.round(d.center, 1).tolist()}")
        else:
            print(f"{fam:18s} none")
    if not found:
        print("no tag found in any family: it may be an ArUco/ARTag marker rather than an AprilTag")
    return 0


if __name__ == "__main__":
    sys.exit(main())
