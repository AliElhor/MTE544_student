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


def position_error(data):
    dx = data["loc_x"] - data["gt_x"]
    dy = data["loc_y"] - data["gt_y"]

    return np.hypot(dx, dy)


def elapsed_time(data):
    return data["stamp"] - data["stamp"][0]


def print_statistics():
    trials = [
        "A_odom",
        "A_pf",
        "B_odom",
        "B_pf",
        "B_num_particles",
        "B_laser_sig"
    ]

    print("\nPOSITION ERROR STATISTICS")
    print("-" * 67)

    print(
        f"{'Trial':<15}"
        f"{'Mean [m]':>12}"
        f"{'Max [m]':>12}"
        f"{'Final [m]':>12}"
        f"{'Time [s]':>12}"
    )

    print("-" * 67)

    for name in trials:
        data = load_trial(name)

        error = position_error(data)
        t = elapsed_time(data)

        print(
            f"{name:<15}"
            f"{error.mean():>12.4f}"
            f"{error.max():>12.4f}"
            f"{error[-1]:>12.4f}"
            f"{t[-1]:>12.2f}"
        )

    print("-" * 67)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--param1",
        default="Modified parameter 1"
    )

    parser.add_argument(
        "--param2",
        default="Modified parameter 2"
    )

    args = parser.parse_args()

    trials = [
        ("B_pf", "Default PF", "tab:blue", "-"),
        ("B_num_particles", args.param1, "tab:orange", "-"),
        ("B_laser_sig", args.param2, "tab:green", "-")
    ]

    fig, ax = plt.subplots(figsize=(8, 4))

    for name, label, colour, style in trials:
        data = load_trial(name)

        t = elapsed_time(data)
        error = position_error(data)

        ax.plot(
            t,
            error,
            label=label,
            color=colour,
            linestyle=style,
            linewidth=1.5
        )

    ax.set_xlabel("Elapsed simulation time [s]")
    ax.set_ylabel("Position error [m]")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        OUTPUT / "figure3_position_errors.png",
        dpi=300,
        bbox_inches="tight"
    )

    print_statistics()

    plt.show()


if __name__ == "__main__":
    main()