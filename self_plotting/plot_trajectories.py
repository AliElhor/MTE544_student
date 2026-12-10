from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pt2"
OUTPUT = ROOT / "plots" / "pt2" / "combined"


def load_trial(name):
    filename = DATA / name / f"{name}_eval.csv"

    return np.genfromtxt(
        filename,
        delimiter=",",
        names=True,
        usecols=range(10),
        autostrip=True
    )


def draw_map(ax):
    image = plt.imread(ROOT / "arena.pgm")

    resolution = 0.05
    origin_x = -5.5
    origin_y = -4.5

    height, width = image.shape[:2]

    ax.imshow(
        image,
        cmap="gray",
        extent=[
            origin_x,
            origin_x + width * resolution,
            origin_y,
            origin_y + height * resolution
        ],
        origin="upper",
        alpha=0.45
    )


def plot_goal(ax, goal, odom, pf, target):
    draw_map(ax)

    # Odometry-only ground truth
    ax.plot(
        odom["gt_x"], odom["gt_y"],
        color="tab:orange",
        linestyle="-",
        label="Odom — ground truth",
        linewidth=1.5
    )

    # Odometry-only estimated trajectory
    ax.plot(
        odom["loc_x"], odom["loc_y"],
        color="tab:orange",
        linestyle="--",
        label="Odom — estimate",
        linewidth=1.5
    )

    # Particle-filter ground truth
    ax.plot(
        pf["gt_x"], pf["gt_y"],
        color="tab:blue",
        linestyle="-",
        label="PF — ground truth",
        linewidth=1.5
    )

    # Particle-filter estimated trajectory
    ax.plot(
        pf["loc_x"], pf["loc_y"],
        color="tab:blue",
        linestyle="--",
        label="PF — estimate",
        linewidth=1.5
    )

    # Start position
    ax.scatter(
        odom["gt_x"][0],
        odom["gt_y"][0],
        color="green",
        marker="o",
        s=35,
        label="Start",
        zorder=5
    )

    # Selected goal position
    ax.scatter(
        target[0], target[1],
        color="black",
        marker="*",
        s=80,
        label="Goal",
        zorder=5
    )

    ax.set_title(f"Goal {goal}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--goal-a", nargs=2,
        type=float, required=True
    )

    parser.add_argument(
        "--goal-b", nargs=2,
        type=float, required=True
    )

    args = parser.parse_args()

    A_odom = load_trial("A_odom")
    A_pf = load_trial("A_pf")

    B_odom = load_trial("B_odom")
    B_pf = load_trial("B_pf")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 5),
        sharex=True,
        sharey=True
    )

    plot_goal(
        axes[0], "A",
        A_odom, A_pf, args.goal_a
    )

    plot_goal(
        axes[1], "B",
        B_odom, B_pf, args.goal_b
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3,
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.13, 1, 1])

    OUTPUT.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        OUTPUT / "figure2_trajectories.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    main()