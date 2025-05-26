import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import psutil
import json

from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from secrets import randbelow
from subprocess import Popen, PIPE

# Defining global variables
beta = 14.7368
pi = 4
pi_vec = 256 * 3
start_n = 5
colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta"]

core = 0
if temp := psutil.cpu_count(logical=False):
    num_cores = temp
else:
    num_cores = 1
cores = [x for x in range(num_cores)]


def bold(text: str) -> str:
    return "\033[1m" + text + "\033[0m"


def save_data(
    data: dict[str, list[int]] | dict[str, list[tuple[int, int]]],
    data_type: str,
    output: str,
) -> None:
    file_name = f"data_{output}_{data_type}.json"
    with open(f"out/{file_name}", "w") as f:
        json.dump(data, f, indent=2)
        print(f"Saved {data_type} data ({bold(file_name)})")


def load_data(
    data_path: str,
) -> dict[str, list[int]] | dict[str, list[tuple[int, int]]]:
    with open(data_path, "r") as f:
        data = json.load(f)
        return data


def get_data(
    binary_type: str,
    impl: str,
    max_n: int,
    seed: int,
    density: float,
    iteration: int,
    run_async: bool = False,
) -> dict[str, list[int | tuple[int, int]]]:
    if binary_type not in ["cost", "timing"]:
        return {}

    global core
    curr_core = core
    if run_async:
        if curr_core > num_cores:
            print("Error: Not enough cores to run asynchronously")
            exit(1)
        core += 1

    res = []
    for n in range(start_n, max_n + 1):
        async_args = [
            "taskset",
            "-c",
            str(cores[curr_core]),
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

        a_arr = []
        b_arr = []
        for _ in range(iteration):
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

            a, b = stdout.decode("utf-8").split("\n")[:-1]
            a_int = int(a.split()[0])
            b_int = int(b.split()[0])
            a_arr.append(a_int)
            b_arr.append(b_int)
        a_arr.sort()
        b_arr.sort()
        mid = len(a_arr) // 2
        a_med = a_arr[mid]
        b_med = b_arr[mid]

        if binary_type == "cost":
            res.append(a_med)
        else:  # binary_type == "timing"
            res.append((a_med, b_med))

    return {impl: res}


def get_ops(
    impls: list[str], max_n: int, seed: int, density: float, iter: int
) -> dict[str, list[int]]:
    ops = {}
    for impl in impls:
        ops |= get_data("cost", impl, max_n, seed, density, iter)

    return ops


def get_ops_async(
    impls: list[str], max_n: int, seed: int, density: float, iter: int
) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(
                get_data, "cost", impl, max_n, seed, density, iter, True
            )
            futures.append(future)

        results = [future.result() for future in futures]
        ops = {k: v for d in results for k, v in d.items()}

    return ops


def get_timings(
    impls: list[str], max_n: int, seed: int, density: float, iter: int
) -> dict[str, list[tuple[int, int]]]:
    timings = {}
    for impl in impls:
        timings |= get_data("timing", impl, max_n, seed, density, iter)

    return timings


def get_timings_async(
    impls: list[str], max_n: int, seed: int, density: float, iter: int
) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(
                get_data, "timing", impl, max_n, seed, density, iter, True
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
    inputs = [x for x in range(start_n, max_n + 1)]
    y_ticks = [10**x for x in range(-6, 6)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # Plot each implementation
    i = 0
    colors = ["black", "darkred", "darkgreen", "navy", "darkmagenta", "darkslategrey"]
    lines = []
    for impl in impls:
        runtimes = [1e-9 * x for x in all_runtimes[impl]]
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
        i += 1

    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=len(impls),
        fontsize=6,
    )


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
    inputs = [x for x in range(start_n, max_n + 1)]
    y_ticks = [2**x for x in range(-4, 11)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # ========================= BOUNDS ========================= #

    # Plot scalar theoretical upper bound
    ax.axhline(y=pi, color="#666", linestyle="--", linewidth=0.75)
    ax.annotate(
        text=r"$\pi$" + f": {pi} ops/cycle",
        xy=(inputs[0], pi * 0.95),
        ha="left",
        va="top",
        color="#666",
        size=6,
    )

    # Plot vector theoretical upper bound
    ax.axhline(y=pi_vec, color="#666", linestyle="--", linewidth=0.75)
    ax.annotate(
        text=r"$\pi_{vec}$" + f": {pi_vec} ops/cycle",
        xy=(inputs[0], pi_vec * 0.95),
        ha="left",
        va="top",
        color="#666",
        size=6,
    )

    # ========================= PLOT ========================= #

    # Plot each implementation
    i = 0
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
    x_ticks = [2**x for x in range(0, 12)]
    y_ticks = [2**x for x in range(-4, 12)]

    ax.xaxis.set_ticks(x_ticks)
    ax.yaxis.set_ticks(y_ticks)

    for x in x_ticks:
        ax.axvline(x=x, ls="-", lw=0.5, c="white")
    for y in y_ticks:
        ax.axhline(y=y, ls="-", lw=0.5, c="white")

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    # ========================= BOUNDS ========================= #

    # Scalar perf bound
    ax.axhline(y=pi, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], pi - 0.2),
        text=r"$\pi$" + f": {pi} ops/cycle",
        size=6,
        ha="left",
        va="top",
        c="#666",
    )

    # Vector perf bound
    ax.axhline(y=pi_vec, lw=0.75, c="#666", ls="--")
    ax.annotate(
        xy=(x_ticks[0], pi_vec + 60),
        text=r"$\pi_{vec}$" + f": {pi_vec} ops/cycle",
        size=6,
        ha="left",
        va="bottom",
        c="#666",
    )

    # Membw bound
    p0 = (0, 0)
    p1 = (1, beta)
    angle_data = np.degrees(np.arctan2(p1[1] - p0[0], p1[0] - p0[0]))
    angle = ax.transData.transform_angles(
        np.array((angle_data,)),
        np.array([x_ticks[0], x_ticks[0] * beta]).reshape((1, 2)),
    )[0]
    ax.plot([0, y_ticks[-1] / beta], [0, y_ticks[-1]], lw=0.75, c="#666", ls="--")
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

    i = 0
    inputs = [n for n in range(start_n, max_n + 1)]
    lines = []
    for impl in impls:
        performances = all_performances[impl]
        ops = all_ops[impl]
        intensities = [
            (
                ops[i]
                / (
                    3 * 3 ** inputs[i] / 8
                    if impl == "bands_in_block"
                    else 4 * 3 ** (inputs[i] - 5)
                )
            )
            for i in range(len(inputs))
        ]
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

        # Annotate first & last input size (n)
        ax.annotate(
            xy=(intensities[0], performances[0]),
            xytext=(intensities[0], performances[0] * 0.9),
            text=f"{inputs[0]}",
            size=6,
            va="top",
            ha="center",
            c=colors[i % len(colors)],
        )
        ax.annotate(
            xy=(intensities[-1], performances[-1]),
            xytext=(intensities[-1], performances[-1] * 1.1),
            text=f"{inputs[-1]}",
            size=6,
            va="bottom",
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
    file_name = f"plot_{name}_{plot_type}.png"
    plt.savefig(
        f"out/{file_name}",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.show()
    plt.close()
    print(f"Generated {plot_type} plot ({bold(file_name)})")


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
    parser.add_argument("-i", "--iteration", dest="iter", default=5)
    parser.add_argument("impls", nargs="+")
    args = parser.parse_args()

    max_n = int(args.max_n)
    seed = int(args.seed)
    density = float(args.density)
    output = str(args.output)
    plot_type = str(args.plot_type)
    run_async = bool(args.run_async)
    iter = int(args.iter)
    impls = args.impls

    ops = {}
    timings = {}
    runtimes = {}
    cycles = {}
    performances = {}
    gen_runtime = False
    gen_performance = False
    gen_roofline = False

    os.makedirs("out", exist_ok=True)
    match plot_type:
        case "all":
            ops = get_ops(impls, max_n, seed, density, iter)
            timings = get_timings(impls, max_n, seed, density, iter)

            runtimes = get_runtimes(timings)
            cycles = get_cycles(timings)
            performances = get_performances(ops, timings)
            gen_runtime = True
            gen_performance = True
            gen_roofline = True
        case "runtime":
            timings = get_timings(impls, max_n, seed, density, iter)

            runtimes = get_runtimes(timings)
            gen_runtime = True
        case "performance":
            ops = get_ops(impls, max_n, seed, density, iter)
            timings = get_timings(impls, max_n, seed, density, iter)

            performances = get_performances(ops, timings)
            gen_performance = True
        case "roofline":
            ops = get_ops(impls, max_n, seed, density, iter)
            timings = get_timings(impls, max_n, seed, density, iter)

            performances = get_performances(ops, timings)
            gen_roofline = True
        case _:
            print(
                "Plot type must be either 'all', 'runtime', 'performance', or 'roofline'"
            )
            exit(1)

    plt.rcParams["font.family"] = "Ubuntu Mono"
    if ops:
        save_data(ops, "ops", output)
    if timings:
        save_data(timings, "timings", output)

    if gen_runtime:
        plot_runtime(runtimes, impls, max_n)
        save_plot("runtime", output)
    if gen_performance:
        plot_performance(performances, impls, max_n)
        save_plot("performance", output)
    if gen_roofline:
        plot_roofline(ops, performances, impls, max_n)
        save_plot("roofline", output)

    print("Exiting script...")
