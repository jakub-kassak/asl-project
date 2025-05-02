import matplotlib.pyplot as plt
from subprocess import Popen, PIPE
import secrets
import argparse


def get_perf(impl_name: str, inputs: list[int]) -> list[tuple[int, int]]:
    # [TODO]: consider running multiple times and get median
    outputs = []
    for n in inputs:
        seed = secrets.randbelow(1_000_000)
        p = Popen(
            [f"./cost_{impl_name}", f"-s {seed}", str(n)],
            stdout=PIPE,
            stderr=PIPE,
        )
        stdout, err = p.communicate()
        p.terminate()
        if err:
            print(f"Error while calling 'cost_{impl_name}'")
            exit(1)
        ops = int(stdout.decode("utf-8").split("\n")[:-1][1])

        p = Popen(
            [f"./cycle_{impl_name}", f"-s {seed}", str(n)],
            stdout=PIPE,
            stderr=PIPE,
        )
        stdout, err = p.communicate()
        p.terminate()
        if err:
            print(f"Error while calling 'cycle_{impl_name}'")
            exit(1)
        cycles = int(stdout.decode("utf-8").split("\n")[:-1][0])

        outputs.append((ops, cycles))

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", dest="max_n", default=16)
    args, impl_names = parser.parse_known_args()

    if len(impl_names) < 1:
        print("usage: performance.py [-n <max_n>] <impl_names...>")
        exit(1)

    max_n = int(args.max_n)

    # Set font
    # plt.rcParams["font.family"] = "Gill Sans"
    plt.rcParams["font.family"] = "Ubuntu Mono"

    # Init (sub)graph
    ax = plt.subplot()
    ax.set_facecolor((0.9, 0.9, 0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Set labels
    ax.xaxis.label.set(text="Input Size (n)")
    ax.yaxis.label.set(
        # text="Performance (ops/cycle)",
        # text="Apple M4 (10 cores) @ 4.4 GHz; compiled with clang-1600.0.26.6\nPerformance (F/C)",
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nPerformance (Ops/Cycle)",
        rotation="horizontal",
        ha="left",
        size=8,
    )
    ax.yaxis.set_label_coords(-0.05, 1.0)

    # Set ticks & horizontal lines
    # ax.set_xscale("log", base=2)
    inputs = [x for x in range(2, max_n + 1)]
    y_ticks = [0.5 * x for x in range(0, 9)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # Plot theoretical upper bound
    ax.axhline(y=4, color="#666", linestyle="--", linewidth=0.75)
    ax.annotate(
        "Theoretical Upper Bound (4 Ops/Cycles)",
        xy=(20, 4 - 0.05),
        ha="right",
        va="top",
        color="#666",
        size=6,
    )

    # Plot each implementation
    i = 0  # Consider hardcoding colormaps (since you already know then names)
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]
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
        # outputs = get_perf(impl, inputs)
        inputs = [x for x in range(2, len(outputs[impl]) + 2)]
        performances = [x[0] / x[1] for x in outputs[impl]]
        # performances = [x[0] / x[1] for x in outputs]
        ax.plot(inputs, performances, c=colors[i], ls="solid", marker="o", markersize=3)
        ax.annotate(
            impl,
            xy=(inputs[-1], performances[-1]),
            xytext=(
                inputs[-1],
                performances[-1] + (0.175 if impl != "u64_lattice" else -0.075),
            ),
            va="top",
            ha="right",
            color=colors[i],
            size=6,
        )
        i += 1

    # Save plot
    plt.savefig(
        "performance_plot.png",
        format="png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.show()
