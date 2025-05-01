import matplotlib.pyplot as plt
import numpy as np
import argparse
import performance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", dest="max_n", default=16)
    args, impl_names = parser.parse_known_args()

    if len(impl_names) < 1:
        print("usage: roofline.py [-n <max_n>] <impl_names...>")
        exit(1)

    max_n = int(args.max_n)

    # Init plots
    # [INFO]: make sure font is installed
    plt.rcParams["font.family"] = "Ubuntu Mono"

    ax = plt.subplot()
    ax.set_facecolor((0.9, 0.9, 0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Set labels
    ax.xaxis.label.set(text="I(n) [ops / bytes]", size=8)
    ax.yaxis.label.set(
        text="Ryzen 7600 @ 3.8 GHz; DDR5 RAM @ 6000 MT/S\n"
        + r"$\pi$ = 4 ops/cycle; $\beta$ = 14.7368 bytes/cycle"
        + "\n"
        + "P(n) [ops / cycle]",
        rotation="horizontal",
        ha="left",
        size=8,
    )
    ax.yaxis.set_label_coords(-0.04, 1.0)

    # Set scales (log-log)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)

    x_ticks = [2**x for x in range(-4, 9)]
    # x_ticks.insert(0, 0.05)
    y_ticks = [2**x for x in range(-8, 5)]
    # y_ticks.insert(0, 0.075)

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
    # ax.axhline(y=16, lw=0.75, c="#333", ls="dashdot")
    # ax.annotate(
    #     xy=(x_ticks[0], 16 - 1),
    #     text=r"$\pi_{vec}$: 16 flops/cycle",
    #     size=6,
    #     va="top",
    #     color="#333",
    # )

    # scalar perf bound
    ax.axhline(y=4, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], 4 + 0.2),
        text=r"$\pi$: 4 ops/cycle",
        size=6,
        ha="left",
        va="bottom",
        c="#666",
    )

    # membw bound
    beta = 14.7368
    p0 = (0, 0)
    p1 = (1, beta)
    angle_data = np.degrees(np.arctan2(p1[1] - p0[0], p1[0] - p0[0]))
    angle = ax.transData.transform_angles(
        np.array((angle_data,)),
        np.array([x_ticks[0], x_ticks[0] * beta]).reshape((1, 2)),
    )[0]
    ax.axline(xy1=p0, xy2=p1, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], x_ticks[0] * beta),
        xytext=(x_ticks[0], 1),
        text=r"$\pi_{membw}$: $P \leq \beta I$",
        size=6,
        ha="left",
        va="bottom",
        c="#666",
        textcoords="offset points",
        rotation=angle,
        rotation_mode="anchor",
    )

    inputs = [x for x in range(2, max_n + 1)]
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]
    i = 0
    for impl in impl_names:
        outputs = performance.get_perf(impl, inputs)
        performances = [x[0] / x[1] for x in outputs]
        intensities = [
            outputs[i][0] / (3 ** (inputs[i]) * 8) for i in range(len(outputs))
        ]
        ax.plot(
            intensities,
            performances,
            color=colors[i],
            marker="o",
            markersize=3,
            # mfc="none",
            mew=1,
        )
        ax.annotate(
            xy=(
                (
                    intensities[-1],
                    performances[-1] - performances[-1] * 0.3,
                )
                if impl != "u64_lattice"
                else (
                    (
                        intensities[0],
                        performances[0] - performances[0] * 0.3,
                    )
                )
            ),
            text=impl,
            size=7,
            ha=("right" if impl != "u64_lattice" else "left"),
            va="top",
            c=colors[i],
        )
        # for j in range(len(inputs)):
        for j in [0, len(inputs) - 1]:
            ax.annotate(
                xy=(intensities[j], performances[j]),
                xytext=(intensities[j], performances[j] - performances[j] * 0.1),
                # arrowprops=dict(arrowstyle="->"),
                text=f"{inputs[j]}",
                # text=f"n={inputs[j]}",
                size=6,
                va="top",
                ha="center",
                c=colors[i],
            )

        i += 1

    plt.savefig(
        "roofline_plot.png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.2
    )
    plt.show()
