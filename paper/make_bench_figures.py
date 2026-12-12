#!/usr/bin/env python3
"""Bench figures for the paper from the stored evaluation curves and session logs.

    python paper/make_bench_figures.py            # reads ~/eye-in-hand-data/eval/*.json and the session logs

Writes paper/fig_bench_conditions.pdf, fig_excitation.pdf, fig_estimators.pdf, fig_paths.pdf, fig_offset.pdf (+ .png).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path.home() / "eye-in-hand-data"
EVAL = DATA / "eval"
OUT = Path(__file__).resolve().parent
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "violet": "#6a4ce2", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": C["muted"], "axes.labelcolor": C["text"], "xtick.color": C["text"], "ytick.color": C["text"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def curve(name: str, est: str = "ls_observer") -> tuple[np.ndarray, np.ndarray, dict]:
    r = json.load(open(EVAL / f"{name}.json"))
    e = r["estimators"][est]
    return np.asarray(e["t_curve"]), np.asarray(e["err_curve"]) * 1e3, e


def label_end(ax, t, y, text, color, dy=0):
    ax.annotate(text, (t[-1], y[-1]), xytext=(4, dy), textcoords="offset points", color=C["text"], fontsize=8, va="center", annotation_clip=False)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf"); fig.savefig(OUT / f"{stem}.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- 1. conditions, bearing only (LS observer)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
series = [("run2_static", "static", C["violet"], "-"), ("sweep_radial", "radial, 8 cm", C["aqua"], "--"),
          ("run2_lateral", "scripted lateral", C["orange"], "-"), ("run2_active", "active, 12 cm", C["blue"], "-")]
offs = {"static": 6, "radial, 8 cm": -6, "scripted lateral": 0, "active, 12 cm": 0}
for name, lab, col, ls in series:
    t, y, e = curve(name)
    ax.plot(t, y, color=col, lw=1.6, ls=ls, label=lab)
    label_end(ax, t, y, lab, col, offs[lab])
ax.axhline(10, color=C["muted"], lw=0.8, ls=":")
ax.text(1.0, 12.5, "1 cm", color=C["muted"], fontsize=7)
ax.set_xlabel("time (s)"); ax.set_ylabel("position error (mm)"); ax.set_xlim(0, 60); ax.set_ylim(0, 150)
ax.set_title("Bearing-only, least-squares observer", fontsize=9, loc="left")
save(fig, "fig_bench_conditions")

# ---------------------------------------------------------------- 2. excitation sweep
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for name, lab, col in (("sweep_a03", "3 cm", C["violet"]), ("sweep_a06", "6 cm", C["orange"]), ("sweep_a12", "12 cm", C["blue"])):
    t, y, e = curve(name)
    ax.plot(t, y, color=col, lw=1.6, label=lab)
    label_end(ax, t, y, f"{lab} amplitude", col)
ax.axhline(10, color=C["muted"], lw=0.8, ls=":")
ax.set_xlabel("time (s)"); ax.set_ylabel("position error (mm)"); ax.set_xlim(0, 60); ax.set_ylim(0, 150)
ax.set_title("Active sweep amplitude, bearing-only, LS observer", fontsize=9, loc="left")
save(fig, "fig_excitation")

# ---------------------------------------------------------------- 3. three estimators on the 12 cm active run
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for est, lab, col, ls in (("observer", "gradient observer", C["orange"], "-"), ("ekf", "EKF", C["aqua"], "--"), ("ls_observer", "LS observer", C["blue"], "-")):
    t, y, e = curve("sweep_a12", est)
    ax.plot(t, y, color=col, lw=1.6, ls=ls, label=lab)
    label_end(ax, t, y, lab, col, {"gradient observer": 0, "EKF": 6, "LS observer": -6}[lab])
ax.axhline(10, color=C["muted"], lw=0.8, ls=":")
ax.set_xlabel("time (s)"); ax.set_ylabel("position error (mm)"); ax.set_xlim(0, 60); ax.set_ylim(0, 150)
ax.set_title("Active, 12 cm, bearing-only: three estimators", fontsize=9, loc="left")
save(fig, "fig_estimators")

# ---------------------------------------------------------------- 4. camera motion and gaze: camera x(t) and tag pixel offset
def window_rows(path, h0, h1, key="host_ts_ns"):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if h0 <= datetime.fromtimestamp(r[key] / 1e9).strftime("%H:%M:%S") <= h1]

st = DATA / "arm_20261201_215757" / "state.jsonl"; cam = DATA / "cam_20261201_215634" / "camera.jsonl"
wins = {"static": ("21:58:52", "21:59:52"), "scripted lateral": ("22:00:05", "22:01:05"), "active, 12 cm": ("22:01:20", "22:02:20")}
cols = {"static": C["violet"], "scripted lateral": C["orange"], "active, 12 cm": C["blue"]}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 3.6), sharex=True)
for lab, (h0, h1) in wins.items():
    rows = [r for r in window_rows(st, h0, h1) if r.get("cam_pos")]
    t0 = rows[0]["host_ts_ns"]; t = np.array([(r["host_ts_ns"] - t0) / 1e9 for r in rows])
    p = np.array([r["cam_pos"] for r in rows])
    d = p - p.mean(axis=0)
    u = np.linalg.svd(d, full_matrices=False)[2][0]     # principal (sweep) direction of this run
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    s = (p - p[0]) @ u * 100                            # displacement along it, cm, from the start
    a1.plot(t, s, color=cols[lab], lw=1.4)
    print(f"fig_paths {lab}: along-sweep displacement {s.min():+.1f} .. {s.max():+.1f} cm")
    frames = window_rows(cam, h0, h1)
    tt, off = [], []
    for r in frames:
        for g in r["tags"]:
            if g["id"] == 1:
                c = np.mean(g["corners"], axis=0); tt.append((r["host_ts_ns"] - t0) / 1e9); off.append(np.hypot(c[0] - 960, c[1] - 600))
    a2.plot(tt, off, color=cols[lab], lw=1.2)
for lab, y in (("static", 85), ("scripted lateral", 380), ("active, 12 cm", 25)):
    a2.annotate(lab, (60, y), xytext=(4, 0), textcoords="offset points", color=C["text"], fontsize=8, va="center", annotation_clip=False)
a1.set_ylabel("camera displacement\nalong the sweep (cm)"); a1.set_title("Camera sweep and tag position in the image", fontsize=9, loc="left")
a2.set_ylabel("tag offset from\nimage centre (px)"); a2.set_xlabel("time (s)"); a2.set_xlim(0, 60)
save(fig, "fig_paths")

# ---------------------------------------------------------------- 5. offset vs range (three placements)
rng = np.array([0.46, 0.55, 0.68]); total = np.array([27, 40, 56]); trans = np.array([25, 37, 53]); along = np.array([12, 15, 16])
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for y, lab, col, m in ((total, "total", C["blue"], "o"), (trans, "transverse", C["orange"], "s"), (along, "along the axis", C["aqua"], "^")):
    ax.plot(rng * 100, y, color=col, lw=1.4, marker=m, ms=5, mec="white", mew=0.8, label=lab)
    ax.annotate(lab, (rng[-1] * 100, y[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8, va="center", annotation_clip=False)
ax.set_xlabel("range (cm)"); ax.set_ylabel("estimate $-$ probe (mm)"); ax.set_xlim(44, 72); ax.set_ylim(0, 65)
ax.set_title("Systematic offset vs range", fontsize=9, loc="left")
save(fig, "fig_offset")
print("figures written to", OUT)

# ---------------------------------------------------------------- 6. simulation: bearing-only median curves, 60 s set
SIM = sorted((DATA.parent / "projects" / "eye-in-hand" / "data" / "sim_results").glob("*/results.json"))
SIM = [p for p in SIM if "curves" in json.load(open(p))]
if SIM:
    r = json.load(open(SIM[-1])); cv = r["curves"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for cond, lab, col, ls in (("static", "static", C["violet"], "-"), ("radial", "radial", C["aqua"], "--"), ("lateral", "scripted lateral", C["orange"], "-"), ("active", "active, 12 cm", C["blue"], "-")):
        c = cv[cond]["bearing"]["ls_observer"]; t = np.array(c["t"]); m = np.array(c["median_m"]) * 1e3
        a1.plot(t, m, color=col, lw=1.6, ls=ls, label=lab)
        if cond != "static":   # the static band spans the whole axis (error = initial error projected on the ray)
            a1.fill_between(t, np.array(c["p25_m"]) * 1e3, np.array(c["p75_m"]) * 1e3, color=col, alpha=0.12, lw=0)
    a1.axhline(10, color=C["muted"], lw=0.8, ls=":"); a1.set_xlim(0, 60); a1.set_ylim(0, 160); a1.set_xlabel("time (s)"); a1.set_ylabel("position error (mm), median and IQR")
    a1.set_title("Simulation, bearing-only, LS observer", fontsize=9, loc="left"); a1.legend(loc="center right", fontsize=7)
    for est, lab, col, ls in (("observer", "gradient observer", C["orange"], "-"), ("ekf", "EKF", C["aqua"], "--"), ("ls_observer", "LS observer", C["blue"], "-")):
        c = cv["active"]["bearing"][est]; t = np.array(c["t"]); m = np.array(c["median_m"]) * 1e3
        a2.plot(t, m, color=col, lw=1.6, ls=ls, label=lab); a2.fill_between(t, np.array(c["p25_m"]) * 1e3, np.array(c["p75_m"]) * 1e3, color=col, alpha=0.12, lw=0)
    a2.axhline(10, color=C["muted"], lw=0.8, ls=":"); a2.set_xlim(0, 60); a2.set_xlabel("time (s)")
    a2.set_title("Simulation, active, three estimators", fontsize=9, loc="left"); a2.legend(loc="upper right", fontsize=7)
    save(fig, "fig_sim")
    print("sim figure from", SIM[-1])
