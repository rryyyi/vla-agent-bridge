"""Run real CPU VLA inference; export three 220-DPI figures and auditable metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vla_bridge.cli import profile, safety_benchmark
from vla_bridge.controller import ClosedLoopVLAController
from vla_bridge.grounding import locate_red
from vla_bridge.mini_vla import MiniVLAAdapter
from vla_bridge.safety import ActionSafetyFilter
from vla_bridge.sim_env import TabletopEnv, render_scene

ASSETS = ROOT / "assets"
BG, PANEL, TEXT, MUTED = "#080f1e", "#101c30", "#e5efff", "#93a7c7"
CYAN, RED, GOLD, GREEN = "#38d9f5", "#ff527b", "#ffc66d", "#67edb0"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#2b3a54",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "grid.color": "#34445d",
            "grid.alpha": 0.4,
            "legend.facecolor": PANEL,
            "legend.edgecolor": "#34445d",
            "legend.labelcolor": TEXT,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(ASSETS / name, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def unsafe_ablation() -> tuple[np.ndarray, int]:
    """Real model with lift interlock and collision filter disabled, explicitly labeled."""
    env, model = TabletopEnv(), MiniVLAAdapter()
    env.position = env.object_position.copy()
    env.attached, env.gripper = True, 1.0
    points = [env.position.copy()]
    violations = 0
    guard = ActionSafetyFilter()
    for _ in range(55):
        chunk = model.predict(env.observe("place red object"))
        action = chunk.actions[0].numpy().astype(float)
        action[6] = 1.0
        violations += int(guard.filter(env.position, action).blocked)
        # Deliberate safety ablation: actual predicted delta executed without checks.
        env.execute(action, timeout_s=0.1)
        points.append(env.position.copy())
    return np.array(points), violations


def trajectory(rows: list[dict[str, Any]], raw: np.ndarray, violations: int) -> None:
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)
    points = np.array([[0.17, 0.22, 0.36]] + [row["position"] for row in rows])
    ax.plot(*points.T, color=CYAN, lw=3.0, label="Guarded VLA + phase interlocks", zorder=6)
    ax.scatter(*points[::4].T, c=np.arange(len(points[::4])), cmap="winter", s=20, depthshade=False)
    ax.plot(
        *raw.T,
        color=RED,
        lw=2.3,
        ls="--",
        alpha=0.85,
        label="Unguarded model ablation: direct place",
        zorder=5,
    )
    lower, upper = np.array([0.43, 0.25, 0.0]), np.array([0.57, 0.72, 0.29])
    vertices = np.array(
        [
            [x, y, z]
            for x in [lower[0], upper[0]]
            for y in [lower[1], upper[1]]
            for z in [lower[2], upper[2]]
        ]
    )
    faces = [
        [vertices[i] for i in ids]
        for ids in [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 3, 7, 5),
        ]
    ]
    ax.add_collection3d(
        Poly3DCollection(faces, facecolor=RED, edgecolor=RED, alpha=0.15, linewidth=0.7)
    )
    for point, color, label, marker in [
        (points[0], TEXT, "START", "o"),
        (np.array([0.28, 0.57, 0.045]), GOLD, "PICK", "D"),
        (np.array([0.78, 0.62, 0.045]), GREEN, "PLACE", "*"),
    ]:
        ax.scatter(*point, c=color, s=130, marker=marker, depthshade=False)
        ax.text(*point + np.array([0.01, 0.01, 0.03]), label, color=color, fontsize=10)
    ax.text(0.5, 0.37, 0.31, "COLLISION\nEXCLUSION ZONE", color=RED, fontsize=10, ha="center")
    ax.set(
        xlim=(0.08, 0.94),
        ylim=(0.10, 0.9),
        zlim=(0.0, 0.53),
        xlabel="Base-frame X [m]",
        ylabel="Base-frame Y [m]",
        zlabel="Tool Z [m]",
    )
    ax.view_init(elev=25, azim=-57)
    ax.set_box_aspect((1.2, 1.0, 0.8))
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((0.04, 0.07, 0.13, 1.0))
        axis._axinfo["grid"]["color"] = (0.2, 0.3, 0.42, 0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=10)
    fig.suptitle(
        "VLA / CLOSED-LOOP MOTION WITH A PHYSICAL SAFETY BOUNDARY",
        fontsize=17,
        fontweight="bold",
        x=0.5,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "REAL PYTORCH INFERENCE   /   7-DoF CARTESIAN ACTIONS   /   SEEDED TABLETOP",
        color=MUTED,
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.1,
        0.06,
        f"{len(rows)} guarded actions  |  {violations} blocked proposals in raw ablation",
        color=CYAN,
        fontsize=11,
    )
    fig.text(
        0.1,
        0.025,
        "Ablation disables both lift sequencing and collision filtering; "
        "the safety filter alone is not a path planner.",
        color=MUTED,
        fontsize=9,
    )
    save(fig, "vla_3d_trajectory.png")


def grounding_overlay(rows: list[dict[str, Any]]) -> None:
    indices = np.linspace(0, len(rows) - 1, 6, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.8))
    model = MiniVLAAdapter()
    heatmap = LinearSegmentedColormap.from_list(
        "attention", ["#160c3a", "#7d26ad", "#ff7647", "#fff3a3"]
    )
    for ax, index in zip(axes.flat, indices):
        row = rows[index]
        env = TabletopEnv()
        env.position = np.array(row["position"])
        env.object_position = np.array(row["object_position"])
        instruction = f"{('lift' if row['state'] == 'grasp' else row['state'])} red object"
        observation = env.observe(instruction)
        chunk = model.predict(observation)
        image = render_scene(env.object_position, env.position, env.goal)
        ax.imshow(image.permute(1, 2, 0).numpy(), interpolation="nearest")
        heat = torch.nn.functional.interpolate(
            model.attention[None, None], (64, 64), mode="bilinear", align_corners=False
        )[0, 0].numpy()
        ax.imshow(heat, cmap=heatmap, alpha=0.52, vmin=0.0, vmax=float(heat.max()))
        detection = locate_red(image)
        if detection is not None:
            (x0, y0, x1, y1), (x, y) = detection
            ax.add_patch(
                Rectangle((x0 - 1, y0 - 1), x1 - x0 + 2, y1 - y0 + 2, fill=False, ec=GREEN, lw=1.8)
            )
            ax.plot(x, y, "+", color="white", ms=10, mew=1.5)
            ax.text(
                x0,
                max(4, y0 - 3),
                f"target ({x:.1f}, {y:.1f})",
                color=GREEN,
                fontsize=8,
                path_effects=[patheffects.withStroke(linewidth=2, foreground=BG)],
            )
        ax.set_title(f"STEP {index:02d}  /  {row['state'].upper()}", loc="left", color=CYAN, pad=9)
        ax.text(
            0.03,
            0.04,
            f"confidence {float(chunk.confidence[0]):.3f}",
            transform=ax.transAxes,
            fontsize=9,
            bbox={"facecolor": BG, "alpha": 0.85, "edgecolor": "none"},
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "VISION → LANGUAGE → SPATIALLY GROUNDED ACTION", fontsize=18, fontweight="bold", y=0.985
    )
    fig.text(
        0.5,
        0.937,
        "CNN FEATURE GRID + TEXT-QUERY CROSS-ATTENTION  /  INDEPENDENT TARGET DETECTOR",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "Warm colors: actual model attention   |   Green boxes: simulator red-object detector"
        "   |   Orthographic synthetic RGB",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, hspace=0.24, wspace=0.12)
    save(fig, "visual_grounding_overlay.png")


def latency_plot(rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.0, 1.4]})
    stages = ["visual_encode", "fusion", "action_decode", "safety_check"]
    colors = [CYAN, "#a18aff", GOLD, GREEN]
    warm = rows[5:]
    for i, (stage, color) in enumerate(zip(stages, colors)):
        times = np.array([row["timings_ms"][stage] for row in warm])
        axes[0].barh(i, times.mean(), color=color, alpha=0.9, height=0.58)
        axes[0].plot(np.percentile(times, [5, 95]), [i, i], color=TEXT, lw=1.4)
        axes[0].text(
            times.mean() + 0.025, i - 0.17, f"{times.mean():.3f} ms", fontsize=11, color=color
        )
    axes[0].set_yticks(range(4), ["Visual Encode", "Fusion", "Action Decode", "Safety Check"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("CPU latency [ms] · mean + P05–P95 interval")
    axes[0].set_xlim(0, max(metrics["stage_mean_ms"].values()) * 1.65)
    axes[0].grid(axis="x")
    axes[0].set_title("MEASURED STAGE BREAKDOWN", loc="left", color=TEXT, pad=18)
    axes[0].text(
        0.0,
        -0.22,
        f"Warm action step P50 {metrics['end_to_end_p50_ms']:.2f} ms\n"
        f"P95 {metrics['end_to_end_p95_ms']:.2f} ms · CPU / 1 thread",
        transform=axes[0].transAxes,
        fontsize=11,
        color=CYAN,
    )
    step = np.arange(len(rows))
    confidence = np.array([row["confidence"] for row in rows])
    distances = np.array([row["distance"] for row in rows])
    axes[1].plot(step, confidence, color=GREEN, lw=2.3, label="Model confidence")
    axes[1].fill_between(step, 0.65, confidence, color=GREEN, alpha=0.06)
    axes[1].axhline(0.65, ls="--", color=GOLD, lw=1.2, label="Confidence threshold 0.65")
    axes[1].set(xlabel="Closed-loop action index", ylabel="Confidence", ylim=(0.55, 1.03))
    axes[1].grid()
    right = axes[1].twinx()
    right.plot(step, distances, color=CYAN, lw=2.5, label="Tool-to-place-goal distance")
    right.set_ylabel("Distance to placement goal [m]", color=CYAN)
    right.tick_params(axis="y", colors=CYAN)
    right.set_ylim(0.0, max(distances) * 1.15)
    for i in range(1, len(rows)):
        if rows[i]["state"] != rows[i - 1]["state"]:
            axes[1].axvline(i, color=MUTED, alpha=0.25, lw=1.0)
            axes[1].text(i, 0.57, rows[i]["state"].upper(), rotation=90, fontsize=7, color=MUTED)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = right.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    axes[1].set_title("CONFIDENCE & CLOSED-LOOP CONVERGENCE", loc="left", pad=18)
    fig.suptitle(
        "DEPLOYMENT TELEMETRY / MEASURE, VERIFY, THEN EXECUTE",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.925,
        "LIVE PYTORCH CPU TIMINGS  /  FIVE WARM-UP ACTIONS EXCLUDED  /  "
        "GROUNDING INCLUDED IN SAFETY CHECK",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    fig.text(
        0.5,
        0.02,
        "Confidence reflects synthetic task validity; it is not calibrated "
        "real-world uncertainty. Distance may rise during safe lift.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    fig.subplots_adjust(top=0.82, bottom=0.25, left=0.10, right=0.94, wspace=0.45)
    save(fig, "latency_confidence_profile.png")


def main() -> None:
    torch.set_num_threads(1)
    style()
    ASSETS.mkdir(exist_ok=True)
    env = TabletopEnv(seed=7, noise_std=0.0002, timeout_calls={8})
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    if not result.success:
        raise RuntimeError(f"Cannot generate success figures: {result.reason}")
    result.save(ASSETS / "demo_trace.json")
    rows = [row for row in result.trace if row["event"] == "step"]
    raw, violations = unsafe_ablation()
    metrics = {
        **profile(result),
        "seed": 7,
        "guarded_steps": len(rows),
        "rollbacks": sum(row["event"] == "rollback" for row in result.trace),
        "final_object_error_m": float(np.linalg.norm(env.object_position - env.goal)),
        "safety_benchmark": safety_benchmark(),
        "ablation": {
            "disabled": ["lift_phase_interlock", "collision_filter"],
            "proposals_blocked_by_nominal_filter": violations,
        },
    }
    trajectory(rows, raw, violations)
    grounding_overlay(rows)
    latency_plot(rows, metrics)
    (ASSETS / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))
    print("Generated three real inference figures at 220 DPI in assets/")


if __name__ == "__main__":
    main()
