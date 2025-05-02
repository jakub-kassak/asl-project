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
        + r"($\pi$ = 4 ops/cycle; $\beta$ = 14.7368 bytes/cycle)"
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

    x_ticks = [2**x for x in range(-4, 12)]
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
    outputs = {}
    outputs["enum_arr"] = [
        (19, 3420),
        (22, 2128),
        (658, 11286),
        (1442, 15048),
        (9155, 61788),
        (71278, 340024),
        (378522, 1296370),
        (2174327, 6960080),
        (11600104, 36046002),
        (56626960, 193604718),
        (336410248, 1413568422),
        (1661915272, 8129697730),
        (7316837670, 39406200941),
        (37612844432, 206727223078),
        (187133552025, 1048989471420),
        (885030333157, 5523640032589),
    ]
    outputs["u64"] = [
        (33, 1786),
        (27, 1482),
        (647, 5244),
        (1176, 6232),
        (6492, 19342),
        (50175, 87780),
        (266393, 316578),
        (1502530, 1367240),
        (7907335, 6295270),
        (37931631, 28607502),
        (231741722, 171990736),
        (1141185550, 927294772),
        (4892335350, 3830036114),
        (25027846493, 21088711192),
        (124265157982, 101064839633),
        (580119702763, 453772760186),
        (3082772021851, 2523993571024),
        (13488803286230, 10352680629985),
        (63533529184040, 50574664215789),
    ]
    outputs["u64_lattice"] = [
        (146, 2774),
        (628, 3838),
        (2278, 8892),
        (8214, 17404),
        (28946, 42674),
        (103193, 134634),
        (361748, 409944),
        (1266349, 1379514),
        (4384348, 4698434),
        (15039326, 15726680),
        (51322491, 52532948),
        (173605904, 177119634),
        (583246568, 614617283),
        (1948833653, 2035232496),
        (6474833497, 6615550188),
        (21400518333, 23535582717),
        (70409503982, 82511609018),
        (230656569645, 252627686988),
        (752680354450, 836856388330),
    ]
    for impl in impl_names:

        inputs = [x for x in range(2, len(outputs[impl]) + 2)]  # remove
        # outputs = performance.get_perf(impl, inputs)
        performances = [x[0] / x[1] for x in outputs[impl]]
        intensities = [
            outputs[impl][i][0] / (3 ** (inputs[i]) * 8)
            for i in range(len(outputs[impl]))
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
