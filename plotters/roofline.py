import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    # Init plots
    # [INFO]: make sure font is installed
    plt.rcParams["font.family"] = "Ubuntu Mono"

    ax = plt.subplot()
    ax.set_facecolor((0.9, 0.9, 0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Set labels
    ax.xaxis.label.set(text="I(n) [flops / bytes]")
    ax.yaxis.label.set(
        text="P(n) [bytes / cycle]",
        rotation="horizontal",
        ha="left",
    )
    ax.yaxis.set_label_coords(-0.04, 1.0)

    # Set scales (log-log)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)

    x_ticks = [2**x for x in range(-2, 6)]
    x_ticks.insert(0, 0.1)
    y_ticks = [2**x for x in range(-1, 6)]
    y_ticks.insert(0, 0.1)

    # Set ticks & grids
    ax.xaxis.set_ticks(x_ticks)
    ax.yaxis.set_ticks(y_ticks)

    for x in x_ticks:
        ax.axvline(
            x=x,
            ls="-",
            lw=0.5,
            c="white",
        )

    for y in y_ticks:
        ax.axhline(
            y=y,
            ls="-",
            lw=0.5,
            c="white",
        )

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    # ===== PLOT ===== #

    # vector perf bound
    ax.axhline(y=16, lw=0.75, c="#333", ls="dashdot")
    ax.annotate(
        xy=(x_ticks[0], 16 - 1),
        text=r"$\pi_{vec}$: 16 flops/cycle",
        size=6,
        va="top",
        color="#333",
    )

    # scalar perf bound
    ax.axhline(y=4, lw=0.75, c="#666", ls="dashed")
    ax.annotate(
        xy=(x_ticks[0], 4 - 0.2),
        text=r"$\pi$: 4 flops/cycle",
        size=6,
        va="top",
        c="#666",
    )

    # membw bound
    beta = 3.2
    p0 = (0, 0)
    p1 = (1, beta)
    angle_data = np.rad2deg(np.arctan2(p1[1] - p0[0], p1[0] - p0[0]))
    angle = ax.transData.transform_angles(
        np.array((angle_data,)),
        np.array([x_ticks[0], x_ticks[0] * beta]).reshape((1, 2)),
    )[0]
    ax.axline(xy1=p0, xy2=p1, lw=0.75, c="black")
    ax.annotate(
        xy=(x_ticks[0], x_ticks[0] * beta),
        xytext=(x_ticks[0], x_ticks[0] * beta + 5),
        text=r"$p \leq \beta I$: 3.2 bytes/cycle",
        size=6,
        va="bottom",
        # transform_rotates_text=True,
        textcoords="offset points",
        rotation=angle,
        rotation_mode="anchor",
    )

    # comp2 (c, d)
    ax.plot(
        1 / 6, 3.2 / 6, color="darkgreen", marker="o", markersize=3, mfc="none", mew=1
    )
    ax.plot(
        1 / 6, 3.2 / 6, color="darkgreen", marker="s", markersize=3, mfc="none", mew=1
    )
    ax.annotate(
        xy=(1 / 6, 3.2 / 6 - 0.05),
        text="comp2 (scalar & vector)",
        size=6,
        va="top",
        c="darkgreen",
    )

    # non-vector (comp1)
    inputs = [5, 20, 40]
    ax.plot(
        [4 * n / 33 for n in inputs],
        [min(4, 12.8 * n / 33) for n in inputs],
        c="darkblue",
        ls="-",
        lw=1,
        marker="o",
        ms=3,
        mew=1,
    )
    ax.annotate(
        xy=(5, 4 - 0.2),
        text=f"comp1 (scalar)",
        size=6,
        va="top",
        c="darkblue",
    )
    ax.annotate(
        xy=(20 / 33, 12.8 * 5 / 33),
        xytext=(20 / 33, 12.8 * 5 / 33 + 0.1),
        text="5",
        size=5,
        va="bottom",
        ha="center",
        # arrowprops=dict(arrowstyle="-", shrinkA=0, shrinkB=0),
        c="black",
    )
    ax.annotate(
        xy=(4 * 20 / 33, 4),
        xytext=(4 * 20 / 33, 4 + 0.2),
        text="20",
        size=5,
        va="bottom",
        ha="center",
        # arrowprops=dict(arrowstyle="-", shrinkA=0, shrinkB=0),
        c="black",
    )
    ax.annotate(
        xy=(4 * 40 / 33, 4),
        xytext=(4 * 40 / 33, 4 + 0.2),
        text="40",
        size=5,
        va="bottom",
        ha="center",
        # arrowprops=dict(arrowstyle="-", shrinkA=0, shrinkB=0),
        c="black",
    )

    # vector (comp1)
    ax.plot(
        [4 * n / 33 for n in inputs],
        [min(16, 12.8 * n / 33) for n in inputs],
        color="indigo",
        ls="-",
        lw=1,
        marker="o",
        ms=3,
        mew=1,
    )
    ax.annotate(
        xy=(5, 16 - 1),
        text=f"comp1 (vector)",
        size=6,
        va="top",
        c="indigo",
    )
    ax.annotate(
        xy=(4 * 40 / 33, 16),
        xytext=(4 * 40 / 33, 16 + 0.5),
        text="40",
        size=5,
        va="bottom",
        ha="center",
        # arrowprops=dict(arrowstyle="-", shrinkA=0, shrinkB=0),
        c="black",
    )
    ax.annotate(
        xy=(4 * 20 / 33, 12.8 * 20 / 33),
        xytext=(4 * 20 / 33, 12.8 * 20 / 33 + 0.5),
        text="20",
        size=5,
        va="bottom",
        ha="center",
        # arrowprops=dict(arrowstyle="-", shrinkA=0, shrinkB=0),
        c="black",
    )

    # (f)
    ax.plot(19 / 32, 1.9, color="darkred", marker="*", markersize=3.5)
    ax.annotate(
        xy=(19 / 32, 1.9 - 0.1),
        text="(f) optimized comp3 [n = 50]",
        size=6,
        va="top",
        c="darkred",
    )

    plt.savefig(
        "roofline_plot.png", format="png", dpi=1200, bbox_inches="tight", pad_inches=0.2
    )
    plt.show()
