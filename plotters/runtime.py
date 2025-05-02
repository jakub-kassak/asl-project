import pandas as pd
import matplotlib.pyplot as plt
import argparse


def plot_min_time_by_impl(csv_path: str):
    # Read CSV
    df = pd.read_csv(csv_path)

    # Normalize time column: strip 'ns', convert to float (microseconds)
    df["time"] = df["time"].str.rstrip("ns").astype(float) / 1e9

    # Group by implementation and n, taking the minimum time
    grp = df.groupby(["impl", "n"], as_index=False)["time"].min()

    # Plot one line per implementation
    plt.figure(figsize=(7, 5))
    for impl, sub in grp.groupby("impl"):
        plt.plot(sub["n"], sub["time"], marker="o", label=impl)

    plt.yscale("log")
    plt.xlabel("n")
    plt.ylabel("Min time (seconds, log scale)")
    plt.title("Runtime by Implementation")
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.legend(title="impl")
    plt.tight_layout()
    plt.show()


# if __name__ == "__main__":
#     import sys
#     if len(sys.argv) != 2:
#         print(f"Usage: {sys.argv[0]} data.csv")
#         sys.exit(1)
#     plot_min_time_by_impl(sys.argv[1])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", dest="max_n", default=16)
    args, impl_names = parser.parse_known_args()

    if len(impl_names) < 1:
        print("usage: runtime.py [-n <max_n>] <impl_names...>")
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
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nRuntime (s)",
        rotation="horizontal",
        ha="left",
        size=8,
    )
    ax.yaxis.set_label_coords(-0.045, 1.0)

    # Set ticks & horizontal lines
    ax.set_yscale("log", base=10)
    inputs = [x for x in range(2, max_n + 1)]
    y_ticks = [10**x for x in range(-6, 6)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # Plot each implementation
    i = 0  # Consider hardcoding colormaps (since you already know then names)
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]
    runtimes = {}
    runtimes["enum_arr"] = [
        10e-9 * 2325,
        10e-9 * 1917,
        10e-9 * 4194,
        10e-9 * 5104,
        10e-9 * 16822,
        10e-9 * 86350,
        10e-9 * 325228,
        10e-9 * 1739711,
        10e-9 * 9002120,
        10e-9 * 48343128,
        10e-9 * 352949057,
        10e-9 * 2029832615,
        10e-9 * 11582286959,
        10e-9 * 53227719991,
        10e-9 * 276292706703,
        10e-9 * 1454757946347,
    ]
    runtimes["u64"] = [
        10e-9 * 1812,
        10e-9 * 1926,
        10e-9 * 2695,
        10e-9 * 2894,
        10e-9 * 6272,
        10e-9 * 23331,
        10e-9 * 80458,
        10e-9 * 343160,
        10e-9 * 1573757,
        10e-9 * 7144721,
        10e-9 * 42946391,
        10e-9 * 231534343,
        10e-9 * 956285350,
        10e-9 * 5262516710,
        10e-9 * 27246281009,
        10e-9 * 120128493521,
        10e-9 * 663824970813,
        10e-9 * 2724735220476,
        10e-9 * 13309822948810,
    ]
    runtimes["u64_lattice"] = [
        10e-9 * 2078,
        10e-9 * 2401,
        10e-9 * 3624,
        10e-9 * 5759,
        10e-9 * 12401,
        10e-9 * 35020,
        10e-9 * 103789,
        10e-9 * 345864,
        10e-9 * 1175386,
        10e-9 * 3928949,
        10e-9 * 13119216,
        10e-9 * 44227478,
        10e-9 * 153467276,
        10e-9 * 502235800,
        10e-9 * 1681332584,
        10e-9 * 5845621987,
        10e-9 * 20634210180,
        10e-9 * 66451138675,
        10e-9 * 219389246408,
    ]
    for impl in impl_names:
        inputs = [x for x in range(2, len(runtimes[impl]) + 2)]
        # outputs = get_perf(impl, inputs)
        # runtimes = [x + i * 100 for x in range(2, max_n + 1)]
        ax.plot(
            inputs, runtimes[impl], c=colors[i], ls="solid", marker="o", markersize=3
        )
        ax.annotate(
            impl,
            xy=(inputs[-1], runtimes[impl][-1]),
            xytext=(
                inputs[-1],
                runtimes[impl][-1] + runtimes[impl][-1] * 1.25,
            ),
            va="top",
            ha="right",
            color=colors[i],
            size=6,
        )
        i += 1

    # Save plot
    plt.savefig(
        "runtime_plot.png",
        format="png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.show()
