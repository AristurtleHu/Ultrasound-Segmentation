"""Question 2: the twelve fixed Chan-Vese runs.

Run from the repository root::

    python codes/q2_chan_vese_experiments.py

The supplied solver in ``codes/q2_chan_vese.py`` is used without modification.
For every initialization and mu the script records global Dice, per-lake
recall, the number of predicted 8-connected components, and the energy
history.  The representative evolution figure uses the joint-envelope
initialization with mu = 0.10.
"""

from __future__ import annotations

import numpy as np

from common import (
    IMAGE_DIR,
    RESULT_DIR,
    component_count,
    components_sorted,
    dice,
    ensure_dirs,
    load_gray,
    load_mask,
    overlay,
    setup_matplotlib,
    write_rows,
)
from q2_chan_vese import segment_water, segment_water_evolution

INITIALIZATIONS = (
    (1, "equal disks", "data/q2/initializations/init_1_equal_disks.png"),
    (2, "checkerboard", "data/q2/initializations/init_2_checkerboard.png"),
    (3, "size-adapted", "data/q2/initializations/init_3_size_adapted.png"),
    (4, "joint envelope", "data/q2/initializations/init_4_joint_envelope.png"),
)
MUS = (0.05, 0.10, 0.25)
REPRESENTATIVE = (4, 0.10)


def main() -> None:
    ensure_dirs()
    plt = setup_matplotlib()

    image = load_gray("data/q2/lakes.jpg")
    reference = load_mask("data/q2/lakes_reference.png")
    lakes = components_sorted(reference)
    if len(lakes) != 4:
        raise RuntimeError(f"expected four reference lakes, found {len(lakes)}")

    rows = []
    masks = {}
    energies = {}
    for number, name, path in INITIALIZATIONS:
        initial = load_mask(path)
        for mu in MUS:
            water, history = segment_water(image, initial, mu)
            recalls = [float((water & lake).sum() / lake.sum()) for lake in lakes]
            rows.append(
                {
                    "initialization": number,
                    "init_name": name,
                    "mu": mu,
                    "global_dice": round(dice(water, reference), 4),
                    "recall_largest": round(recalls[0], 4),
                    "recall_2": round(recalls[1], 4),
                    "recall_3": round(recalls[2], 4),
                    "recall_smallest": round(recalls[3], 4),
                    "components": component_count(water),
                    "iterations": len(history),
                    "final_energy": round(history[-1], 6) if history else "",
                    "water_fraction": round(float(water.mean()), 4),
                }
            )
            masks[(number, mu)] = water
            energies[(number, mu)] = history
            print(
                f"init {number} ({name:13s}) mu={mu:.2f} "
                f"Dice={rows[-1]['global_dice']:.3f} "
                f"recall={[round(r, 2) for r in recalls]} "
                f"components={rows[-1]['components']} iters={len(history)}"
            )
    write_rows("results/q2_metrics.csv", rows)

    # --- Figure: supplied initializations. -----------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.4))
    for ax, (number, name, path) in zip(axes, INITIALIZATIONS):
        overlay(ax, image, load_mask(path), colors=("cyan",))
        ax.set_title(f"{number}. {name}")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q2_initializations.png")
    plt.close(fig)

    # --- Figure: final masks in a common 4 x 3 layout. ------------------------
    fig, axes = plt.subplots(len(INITIALIZATIONS), len(MUS), figsize=(9.6, 12.2))
    for i, (number, name, _) in enumerate(INITIALIZATIONS):
        for j, mu in enumerate(MUS):
            ax = axes[i, j]
            overlay(ax, image, reference, masks[(number, mu)], colors=("lime", "red"))
            ax.set_title(f"{name}, mu={mu:.2f}, Dice={dice(masks[(number, mu)], reference):.3f}")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q2_final_masks.png")
    plt.close(fig)

    # --- Figure: representative contour evolution. ----------------------------
    number, mu = REPRESENTATIVE
    initial = load_mask(dict((n, p) for n, _, p in INITIALIZATIONS)[number])
    snapshots, history = segment_water_evolution(image, initial, mu)
    fig, axes = plt.subplots(1, len(snapshots), figsize=(15.0, 3.4))
    for ax, (iteration, water) in zip(axes, snapshots):
        overlay(ax, image, reference, water, colors=("lime", "red"))
        ax.set_title(f"iteration {iteration}")
    fig.suptitle(f"Joint-envelope initialization, mu={mu:.2f}", y=1.02)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q2_evolution.png")
    plt.close(fig)

    # --- Figure: energy histories. -------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), sharey=True)
    for ax, mu in zip(axes, MUS):
        for number, name, _ in INITIALIZATIONS:
            history = energies[(number, mu)]
            ax.plot(np.arange(len(history)), history, label=name, linewidth=1.1)
        ax.set_title(f"mu={mu:.2f}")
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Chan-Vese energy")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q2_energy.png")
    plt.close(fig)

    # --- Figure: representative per-lake behaviour. ---------------------------
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    selected = [(1, 0.05), (1, 0.25), (3, 0.10), (4, 0.10)]
    for ax, (number, mu) in zip(axes.ravel(), selected):
        overlay(ax, image, reference, masks[(number, mu)], colors=("lime", "red"))
        row = next(r for r in rows if r["initialization"] == number and r["mu"] == mu)
        ax.set_title(
            f"{row['init_name']}, mu={mu:.2f}: Dice={row['global_dice']:.3f}, "
            f"components={int(row['components'])}"
        )
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q2_representative.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
