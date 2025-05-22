import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import psutil

from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from secrets import randbelow
from subprocess import Popen, PIPE

plt.rcParams["font.family"] = "Ubuntu Mono"
beta = 14.7368
core = 0
cores = sorted(
    {
        int(open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read().strip())
        for cpu in range(psutil.cpu_count())
        if os.path.exists(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id")
    }
)
num_cores = psutil.cpu_count(logical=False)


def bold(text: str) -> str:
    return "\033[1m" + text + "\033[0m"


def get_data(
    binary_type: str,
    impl: str,
    max_n: int,
    seed: int,
    density: float,
    run_async: bool = False,
) -> dict[str, list[int | tuple[int, int]]]:
    if binary_type not in ["cost", "timing"]:
        return {}

    global core
    curr_core = core
    if run_async:
        core = (core + 1) % num_cores

    res = []
    for n in range(2, max_n + 1):
        async_args = [
            "taskset",
            "-c",
            str(cores[curr_core % num_cores]),
            f"build/{binary_type}_{impl}",
            "-s",
            str(seed),
            "-d",
            str(density),
            str(n),
        ]
        args = [
            f"build/{binary_type}_{impl}",
            "-s",
            str(seed),
            "-d",
            str(density),
            str(n),
        ]

        p = Popen(
            async_args if run_async else args,
            stdout=PIPE,
            stderr=PIPE,
        )
        stdout, err = p.communicate()
        if err:
            print(f"Error while calling {bold(f"{binary_type}_{impl}")}: {err}")
            exit(1)
        p.terminate()

        if binary_type == "cost":
            num_ops_line, _ = stdout.decode("utf-8").split("\n")[:-1]
            num_ops = int(num_ops_line.split()[0])
            res.append(num_ops)
        else:  # binary_type == "timing"
            num_cycles_line, ns_line = stdout.decode("utf-8").split("\n")[:-1]
            num_cycles = int(num_cycles_line.split()[0])
            ns = int(ns_line.split()[0])
            res.append((num_cycles, ns))

    if run_async:
        core = (core + 1) % num_cores

    return {impl: res}


def get_ops(
    impls: list[str], max_n: int, seed: int, density: float
) -> dict[str, list[int]]:
    ops = {}
    for impl in impls:
        ops |= get_data("cost", impl, max_n, seed, density)

    return ops


def get_ops_async(
    impls: list[str], max_n: int, seed: int, density: float
) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(get_data, "cost", impl, max_n, seed, density, True)
            futures.append(future)

        results = [future.result() for future in futures]
        ops = {k: v for d in results for k, v in d.items()}

    return ops


def get_timings(
    impls: list[str], max_n: int, seed: int, density: float
) -> dict[str, list[int]]:
    timings = {}
    for impl in impls:
        timings |= get_data("timing", impl, max_n, seed, density)

    return timings


def get_timings_async(
    impls: list[str], max_n: int, seed: int, density: float
) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(
                get_data, "timing", impl, max_n, seed, density, True
            )
            futures.append(future)

        results = [future.result() for future in futures]
        timings = {k: v for d in results for k, v in d.items()}

    return timings


def get_cycles(timings: dict[str, list[tuple[int, int]]]) -> dict[str, list[int]]:
    cycles = {k: [x[0] for x in v] for k, v in timings.items()}
    return cycles


def get_runtimes(timings: dict[str, list[tuple[int, int]]]) -> dict[str, list[int]]:
    runtimes = {k: [x[1] for x in v] for k, v in timings.items()}
    return runtimes


def get_performances(
    ops: dict[str, list[int]], timings: dict[str, list[tuple[int, int]]]
) -> dict[str, list[float]]:
    cycles = get_cycles(timings)
    performances = {k: [a / b for a, b in zip(ops[k], cycles[k])] for k in ops}

    return performances


def init_plot():
    # Init (sub)plot
    ax = plt.subplot()
    ax.set_facecolor((0.9, 0.9, 0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_runtime(all_runtimes: dict[str, list[int]], impls: list[str], max_n: int):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=8)
    ax.yaxis.label.set(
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
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta", "darkslategrey"]
    lines = []
    for impl in impls:
        runtimes = [10e-9 * x for x in all_runtimes[impl]]
        (line,) = ax.plot(
            inputs,
            runtimes,
            c=colors[i % len(colors)],
            ls="solid",
            marker="o",
            markersize=3,
            label=impl,
        )
        lines.append(line)
        # ax.annotate(
        #     impl,
        #     xy=(inputs[-1], runtimes[-1]),
        #     xytext=(
        #         inputs[-1],
        #         runtimes[-1] + runtimes[-1] * 1.25,
        #     ),
        #     va="top",
        #     ha="right",
        #     color=colors[i % len(colors)],
        #     size=6,
        # )
        ax.legend(
            handles=lines,
            loc="upper center",
            facecolor="none",
            edgecolor="none",
            ncol=len(impls),
            fontsize=6,
        )
        i += 1


def plot_performance(
    all_performances: dict[str, list[float]], impls: list[str], max_n: int
):
    ax = init_plot()
    ax.set_yscale("log", base=2)
    ax.minorticks_off()

    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=8)
    ax.yaxis.label.set(
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nPerformance (Ops/Cycle)",
        rotation="horizontal",
        ha="left",
        size=8,
    )
    ax.yaxis.set_label_coords(-0.05, 1.0)

    # Set ticks & horizontal lines
    inputs = [x for x in range(2, max_n + 1)]
    y_ticks = [2**x for x in range(-10, 11)]
    # y_ticks = [2 * x for x in range(0, 17)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # Plot theoretical upper bound
    pi = 4
    ax.axhline(y=pi, color="#666", linestyle="--", linewidth=0.75)
    ax.annotate(
        f"Theoretical Upper Bound ({pi} Ops/Cycles)",
        xy=(inputs[0], pi - 0.05),
        ha="left",
        va="top",
        color="#666",
        size=6,
    )
    pi_vec = 3 * 256
    ax.axhline(y=pi_vec, color="#666", linestyle="--", linewidth=0.75)
    ax.annotate(
        f"Vectorized Theoretical Upper Bound ({pi_vec} Ops/Cycles)",
        xy=(inputs[0], pi_vec - 0.05),
        ha="left",
        va="top",
        color="#666",
        size=6,
    )

    # Plot each implementation
    i = 0  # Consider hardcoding colormaps (since you already know then names)
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]
    lines = []
    for impl in impls:
        performances = all_performances[impl]
        (line,) = ax.plot(
            inputs,
            performances,
            c=colors[i % len(colors)],
            ls="solid",
            marker="o",
            markersize=3,
            label=impl,
        )
        lines.append(line)
        # ax.annotate(
        #     impl,
        #     xy=(inputs[-1], performances[-1]),
        #     xytext=(
        #         inputs[-1],
        #         performances[-1] + (0.175 if impl != "u64_lattice" else -0.075),
        #     ),
        #     va="top",
        #     ha="right",
        #     color=colors[i % len(colors)],
        #     size=6,
        # )
        i += 1
    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=len(impls),
        fontsize=6,
    )


def plot_roofline(
    all_ops: dict[str, list[int]],
    all_performances: dict[str, list[float]],
    impls: list[str],
    max_n: int,
):
    ax = init_plot()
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

    # Set ticks & grids
    x_ticks = [2**x for x in range(-2, 8)]
    y_ticks = [2**x for x in range(-11, 12)]

    ax.xaxis.set_ticks(x_ticks)
    ax.yaxis.set_ticks(y_ticks)

    for x in x_ticks:
        ax.axvline(x=x, ls="-", lw=0.5, c="white")
    for y in y_ticks:
        ax.axhline(y=y, ls="-", lw=0.5, c="white")

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    # ========================= BOUNDS ========================= #

    # scalar perf bound
    pi = 4
    ax.axhline(y=pi, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], pi + 0.2),
        text=r"$\pi$" + f": {pi} ops/cycle",
        size=6,
        ha="left",
        va="bottom",
        c="#666",
    )

    # vector perf bound
    pi_vec = 3 * 256
    ax.axhline(y=pi_vec, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], pi_vec + 0.2),
        text=r"$\pi_{vec}$" + f": {pi_vec} ops/cycle",
        size=6,
        ha="left",
        va="bottom",
        c="#666",
    )

    # membw bound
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

    # ========================= PLOT ========================= #

    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]
    i = 0
    inputs = [n for n in range(2, max_n + 1)]
    lines = []
    for impl in impls:
        performances = all_performances[impl]
        ops = all_ops[impl]
        intensities = [ops[i] / (3 ** (inputs[i]) * 4) for i in range(len(inputs))]
        (line,) = ax.plot(
            intensities,
            performances,
            color=colors[i % len(colors)],
            marker="o",
            markersize=3,
            mew=1,
            label=impl,
        )
        lines.append(line)

        # ax.annotate(
        #     xy=(
        #         (
        #             intensities[-1],
        #             performances[-1] - performances[-1] * 0.3,
        #         )
        #         if impl != "u64_lattice"
        #         else (
        #             (
        #                 intensities[0],
        #                 performances[0] - performances[0] * 0.3,
        #             )
        #         )
        #     ),
        #     text=impl,
        #     size=7,
        #     ha=("right" if impl != "u64_lattice" else "left"),
        #     va="top",
        #     c=colors[i % len(colors)],
        # )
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
                c=colors[i % len(colors)],
            )

        i += 1

    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=len(impls),
        fontsize=6,
    )


def save_plot(plot_type, name):
    plt.savefig(
        f"out/plot_{name}_{plot_type}.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.show()
    plt.close()
    print(f"Generated {plot_type} plot ({bold(f"plot_{name}_{plot_type}.png")})")


if __name__ == "__main__":
    curr_date = datetime.now().strftime("%m-%d_%H:%M")

    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--max_n", dest="max_n", default=16)
    parser.add_argument("-s", "--seed", dest="seed", default=randbelow(1_000_000))
    parser.add_argument("-d", "--density", dest="density", default=0.5)
    parser.add_argument("-o", "--output", dest="output", default=curr_date)
    parser.add_argument(
        "-t",
        "--type",
        dest="plot_type",
        default="all",
        choices=("all", "runtime", "performance", "roofline"),
    )
    parser.add_argument(
        "-a", "--async", dest="run_async", action="store_true", default=False
    )
    parser.add_argument("impls", nargs="+")
    args = parser.parse_args()

    max_n = int(args.max_n)
    seed = int(args.seed)
    density = float(args.density)
    output = str(args.output)
    plot_type = str(args.plot_type)
    run_async = bool(args.run_async)
    impls = args.impls

    ops = {}
    timings = {}
    runtimes = {}
    cycles = {}
    performances = {}
    roofline = False

    os.makedirs("out", exist_ok=True)
    match plot_type:
        case "all":
            ops = get_ops(impls, max_n, seed, density)
            timings = get_timings(impls, max_n, seed, density)
            runtimes = get_runtimes(timings)
            cycles = get_cycles(timings)
            performances = get_performances(ops, timings)
            roofline = True
        case "runtime":
            timings = get_timings(impls, max_n, seed, density)
            runtimes = get_runtimes(timings)
        case "performance":
            ops = get_ops(impls, max_n, seed, density)
            timings = get_timings(impls, max_n, seed, density)
            performances = get_performances(ops, timings)
        case "roofline":
            ops = get_ops(impls, max_n, seed, density)
            timings = get_timings(impls, max_n, seed, density)
            performances = get_performances(ops, timings)
            roofline = True
        case _:
            print(
                "Plot type must be either 'all', 'runtime', 'performance', or 'roofline'"
            )
            exit(1)

    if runtimes:
        plot_runtime(runtimes, impls, max_n)
        save_plot("runtime", output)
    if performances:
        plot_performance(performances, impls, max_n)
        save_plot("performance", output)
    if roofline:
        plot_roofline(ops, performances, impls, max_n)
        save_plot("roofline", output)

    print("Exiting script...")
