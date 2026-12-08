#!/usr/bin/env python3
"""S5-19.1 viewer environment check (report 17.3 S191-V3). Synthetic points only; no real data is read.

Standalone: numpy + pyvista only (no Stage5 import, no torch). Copy this one file to the viewing machine and run

    python check_s5_19_p1_viewer_env.py              # opens an interactive window
    python check_s5_19_p1_viewer_env.py --offscreen  # renders without a window (NOT a substitute for the above)

The window shows a synthetic "bone" (a bent tube of points over frames), a synthetic GT, and two synthetic
predictions A / B in three linked panels (GT | A | B), with the controls the S5-19.1 viewer needs:

    checkbox (bottom left)  show / hide the faint background layer
    checkbox (next to it)   show / hide GT overlaid on the A and B panels
    two sliders (bottom)    frame range min / max
    keys                    r: reset the camera to the common bounds   x / y / z: views along an axis
                            q: close

Nothing is written: no screenshot, no file, no network use. After the window closes, the script asks a few
yes/no questions and prints a summary that contains only versions, platform facts and the answers.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

N_FRAMES = 40
POINTS_PER_FRAME = 400
SEED = 20261204


def synthetic() -> dict[str, np.ndarray]:
    """A bent tube along the frame axis (bone), noise points (background), GT = tube, A / B = noisy predictions."""
    rng = np.random.default_rng(SEED)
    frames = np.repeat(np.arange(N_FRAMES), POINTS_PER_FRAME)
    t = frames / (N_FRAMES - 1)
    n = frames.size
    background = rng.uniform(-1.0, 1.0, size=(n, 3)) * np.array([1.0, 1.0, 0.0]) + np.c_[np.zeros(n), np.zeros(n), t]
    bone = rng.random(n) < 0.15
    angle = rng.uniform(0, 2 * np.pi, n)
    centre = np.c_[0.3 * np.sin(np.pi * t), 0.2 * t, t]
    tube = centre + 0.08 * np.c_[np.cos(angle), np.sin(angle), np.zeros(n)]
    xyz = np.where(bone[:, None], tube, background)
    gt = bone.copy()
    a = gt & (rng.random(n) > 0.25) | (~gt & (rng.random(n) < 0.01))            # misses some, a few far FPs
    b = gt & (rng.random(n) > 0.10) | (~gt & (frames > 30) & (rng.random(n) < 0.03))
    return {"xyz": xyz.astype(np.float32), "frames": frames, "gt": gt, "a": a, "b": b}


def common_transform(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """One centre and one isotropic scale for every layer (the viewer spec rule); range 0 -> scale 1."""
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    span = float((hi - lo).max())
    return (lo + hi) / 2.0, (1.0 / span if span > 0 else 1.0)


def build(pv, data: dict, *, off_screen: bool):
    centre, scale = common_transform(data["xyz"])
    xyz = (data["xyz"] - centre) * scale
    bounds = [float(v) for pair in zip(xyz.min(axis=0), xyz.max(axis=0)) for v in pair]
    plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 650), off_screen=off_screen,
                         title="S5-19.1 viewer environment check (synthetic data)")
    plotter.enable_depth_peeling()                   # the viewer spec rule: positives must not hide behind the background
    state = {"lo": 0, "hi": N_FRAMES - 1, "background": True, "gt_overlay": False}
    panels = (("GT", None), ("A", "a"), ("B", "b"))

    def draw() -> None:
        keep = (data["frames"] >= state["lo"]) & (data["frames"] <= state["hi"])
        for column, (title, key) in enumerate(panels):
            plotter.subplot(0, column)
            layers = [("bg", keep, "lightgray", 0.15, state["background"])]
            if key is None:
                layers.append(("gt", keep & data["gt"], "royalblue", 1.0, True))
            else:
                layers.append(("gt", keep & data["gt"], "royalblue", 0.35, state["gt_overlay"]))
                layers.append(("pred", keep & data[key], "orangered", 1.0, True))   # same style for A and B
            for name, mask, color, opacity, visible in layers:
                actor_name = f"{name}_{column}"
                if not visible or not mask.any():
                    plotter.remove_actor(actor_name, render=False)
                    continue
                plotter.add_mesh(pv.PolyData(xyz[mask]), color=color, opacity=opacity, point_size=4,
                                 render_points_as_spheres=False, name=actor_name, reset_camera=False)
            plotter.add_text(f"{title}   frames {state['lo']}-{state['hi']}", font_size=10, name=f"title_{column}")
        plotter.render()

    def set_flag(flag: str):
        def callback(value: bool) -> None:
            state[flag] = bool(value)
            draw()
        return callback

    def set_range(which: str):
        def callback(value: float) -> None:
            state[which] = int(round(value))
            if state["lo"] > state["hi"]:
                state["lo" if which == "hi" else "hi"] = state[which]
            draw()
        return callback

    draw()
    plotter.link_views()
    plotter.subplot(0, 0)
    plotter.add_checkbox_button_widget(set_flag("background"), value=True, position=(10, 10), size=30)
    plotter.add_checkbox_button_widget(set_flag("gt_overlay"), value=False, position=(50, 10), size=30)
    plotter.subplot(0, 1)
    plotter.add_slider_widget(set_range("lo"), rng=[0, N_FRAMES - 1], value=0, title="frame min",
                              pointa=(0.1, 0.1), pointb=(0.9, 0.1), fmt="%.0f")
    plotter.subplot(0, 2)
    plotter.add_slider_widget(set_range("hi"), rng=[0, N_FRAMES - 1], value=N_FRAMES - 1, title="frame max",
                              pointa=(0.1, 0.1), pointb=(0.9, 0.1), fmt="%.0f")

    def reset() -> None:
        plotter.reset_camera(bounds=bounds)          # the common bounds, never one layer's
        plotter.render()

    plotter.add_key_event("r", reset)
    plotter.add_key_event("x", lambda: (plotter.view_yz(), plotter.render()))
    plotter.add_key_event("y", lambda: (plotter.view_xz(), plotter.render()))
    plotter.add_key_event("z", lambda: (plotter.view_xy(), plotter.render()))
    reset()
    return plotter


def ask(question: str) -> str:
    while True:
        answer = input(f"{question} [y/n] ").strip().lower()
        if answer in ("y", "n"):
            return answer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offscreen", action="store_true")
    args = parser.parse_args()
    import pyvista as pv
    import vtk
    print("python  :", sys.version.split()[0], platform.machine())
    print("platform:", platform.system(), platform.release(), platform.mac_ver()[0] or "")
    print("numpy   :", np.__version__)
    print("pyvista :", pv.__version__)
    print("vtk     :", vtk.vtkVersion.GetVTKVersion())
    data = synthetic()
    plotter = build(pv, data, off_screen=args.offscreen)
    if args.offscreen:
        plotter.render()
        plotter.close()
        print("offscreen render: ok (an interactive window was NOT tested)")
        return 0
    start = time.monotonic()
    plotter.show()
    seconds = time.monotonic() - start
    print(f"window closed normally after {seconds:.0f} s")
    answers = {
        "window_opened": ask("Did the window open with three panels (GT | A | B)?"),
        "rotate_pan_zoom": ask("Could you rotate, pan and zoom with the mouse / trackpad?"),
        "linked_views": ask("Did the three panels move together?"),
        "checkboxes": ask("Did the two checkboxes hide / show the background and the GT overlay?"),
        "sliders": ask("Did the two sliders change the frame range in all panels?"),
        "keys": ask("Did r (reset) and x / y / z (axis views) work?"),
        "responsive": ask("Was the response fast enough to work with?"),
    }
    print("summary (shareable: versions and answers only)")
    for key, value in answers.items():
        print(f"  {key}: {value}")
    return 0 if all(v == "y" for v in answers.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
