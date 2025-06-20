import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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
# beta = 14.7368
beta = 9.1429  # 32 / 3.5
pi = 64 * 4
pi_vec = 256 * 3
start_n = 0
N = 20
colors = [
    "black",
    "darkred",
    "darkgreen",
    "navy",
    "rebeccapurple",
    # "saddlebrown",
    "darkgoldenrod",
    "seagreen",
    "steelblue",
]

disk_usage = {}

# For Async
core = 0
if temp := psutil.cpu_count(logical=False):
    num_cores = temp
else:
    num_cores = 1
cores = [x for x in range(num_cores)]

# Plot Settings
plt.rcParams["font.family"] = "Ubuntu Mono"
plt.rcParams["figure.dpi"] = 300
px = 1 / plt.rcParams["figure.dpi"]  # pixel in inches


def bold(text: str) -> str:
    return "\033[1m" + text + "\033[0m"


def get_plot_cols(size: int):
    # if size <= 3:
    #     return 3

    # if size % 4 < 3:
    #     return 3
    # return 4
    return 2


def _get_memory(impl: str, n: int):
    return 2 ** N
    match impl:
        case _ if impl in ["base", "u64_lattice_bit_ops_reuse"]:
            return 32 * 3 ** (n - 5)
        case _ if (
            impl.startswith("positive_bands")
            or impl.startswith("bands_blocked")
            or impl
            in [
                "bands_in_block",
                "bands_aligned",
            ]
        ):
            return 2 * 3 * 3**n / 8
        case _ if impl in ["small_mem", "small_mem2", "small_mem_blocked"]:
            return 3 * 2**n / 8
        case _:
            return 3 * 3**n / 8


def get_intensities(impl: str, ops: list[int], max_n: int):
    return [ops[i] / _get_memory(impl, i + start_n) for i in range(max_n - start_n + 1)]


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
    iteration: int,
    seed: int,
    impl: str,
    max_n: int,
    density: float,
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
    dis_arr_res = []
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
        disk_arr = []
        for _ in range(iteration):
            p = Popen(
                async_args if run_async else args,
                stdout=PIPE,
                stderr=PIPE,
            )
            stdout, err = p.communicate()
            if err:
                print(
                    f"Error while calling {bold(f'{binary_type}_{impl}')}: {err}")
                exit(1)
            p.terminate()

            a, b = stdout.decode("utf-8").split("\n")[:-1]
            a_int = int(a.split()[0])
            b_int = int(b.split()[0])
            a_arr.append(a_int)
            b_arr.append(b_int)
            try:
                data_size = os.path.getsize("/tmp/data.bin")
                header_size = os.path.getsize("/tmp/header.bin")
                disk_arr.append(data_size + header_size)
            except OSError as e:
                if impl.startswith("small"):
                    print(f"Error getting size of /tmp/data.bin: {e}")
                disk_arr.append(float("nan"))

        a_arr.sort()
        b_arr.sort()
        disk_arr.sort()
        mid = len(a_arr) // 2
        a_med = a_arr[mid] if len(a_arr) % 2 else (
            a_arr[mid - 1] + a_arr[mid]) / 2
        b_med = b_arr[mid] if len(b_arr) % 2 else (
            b_arr[mid - 1] + b_arr[mid]) / 2
        disk_med = disk_arr[mid] if len(disk_arr) % 2 else (
            disk_arr[mid - 1] + disk_arr[mid]) / 2
        dis_arr_res.append(disk_med)

        if binary_type == "cost":
            res.append(a_med)
        else:  # binary_type == "timing"
            res.append((a_med, b_med))

    # if binary_type == "timing":
    disk_usage[f"{impl}-{density}"] = dis_arr_res
    return {f"{impl}-{density}": res}


def get_ops(impls: list[dict], seed: int, iter: int) -> dict[str, list[int]]:
    ops = {}
    for impl in impls:
        ops |= get_data("cost", iter, seed, impl["impl"], impl["n"], impl["d"])

    return ops


def get_ops_async(impls: list[dict], seed: int, iter: int) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(
                get_data, "cost", iter, seed, impl["impl"], impl["n"], impl["d"], True
            )
            futures.append(future)

        results = [future.result() for future in futures]
        ops = {k: v for d in results for k, v in d.items()}

    return ops


def get_timings(
    impls: list[dict], seed: int, iter: int
) -> dict[str, list[tuple[int, int]]]:
    timings = {}
    for impl in impls:
        timings |= get_data("timing", iter, seed,
                            impl["impl"], impl["n"], impl["d"])

    return timings


def get_timings_async(impls: list[dict], seed: int, iter: int) -> dict[str, list[int]]:
    with ProcessPoolExecutor() as executor:
        futures = []
        for impl in impls:
            future = executor.submit(
                get_data, "cost", iter, seed, impl["impl"], impl["n"], impl["d"], True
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
    _, ax = plt.subplots(figsize=(2250 * px, 1800 * px))
    ax.set_facecolor((0.9, 0.9, 0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_runtime(all_runtimes: dict[str, list[int]], impls: list[dict], max_n: int):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=16)
    ax.yaxis.label.set(
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nRuntime (s)",
        rotation="horizontal",
        ha="left",
        size=16,
    )
    ax.yaxis.set_label_coords(-0.06, 1.0)

    # Set ticks & horizontal lines
    ax.set_yscale("log", base=10)
    ax.minorticks_off()
    inputs = [x for x in range(start_n, max_n + 1)]
    y_ticks = [10**x for x in range(-7, 4)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=1)

    # Plot each implementation
    i = 0
    lines = []
    for impl in impls:
        runtimes = [
            1e-9 * x for x in all_runtimes[f"{impl['impl']}-{impl['d']}"]]
        (line,) = ax.plot(
            inputs[: impl["n"] - start_n + 1],
            runtimes,
            c=colors[i % len(colors)],
            ls="dotted" if impl["impl"] == "bands_no_work" else "solid",
            lw=2.5,
            marker="o",
            markersize=5,
            label=f"{impl['impl']}-{impl['d']}",
        )
        lines.append(line)
        i += 1

    ax.legend(
        handles=lines,
        handlelength=1,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(lines)),
        fontsize=10,
    )


def plot_performance(
    all_performances: dict[str, list[float]], impls: list[dict], max_n: int
):
    ax = init_plot()
    ax.set_yscale("log", base=2)
    ax.minorticks_off()

    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=16)
    ax.yaxis.label.set(
        text="Ryzen 5600 @ 3.5 GHz; compiled with gcc 13.3.0\nPerformance (Ops/Cycle)",
        rotation="horizontal",
        ha="left",
        size=16,
    )
    ax.yaxis.set_label_coords(-0.06, 1.0)

    # Set ticks & horizontal lines
    inputs = [x for x in range(start_n, max_n + 1)]
    xticks = inputs[:]
    xticks[4] = 7
    xticks[5] = 8
    y_ticks = [2**x for x in range(-5, 15, 2)]
    ax.xaxis.set_ticks(inputs)
    ax.xaxis.set_ticklabels(xticks)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=1)

    # ========================= BOUNDS ========================= #

    # Plot scalar theoretical upper bound
    ax.axhline(y=pi, color="#666", linestyle="--", linewidth=1.25, alpha=0.75)
    ax.annotate(
        text=r"$\pi$" + f": {pi} ops/cycle",
        xy=(inputs[0], pi * 0.95),
        ha="left",
        va="top",
        color="#666",
        size=10,
    )

    # Plot vector theoretical upper bound
    ax.axhline(y=pi_vec, color="#666", linestyle="--", linewidth=1.25, alpha=0.75)
    ax.annotate(
        text=r"$\pi_{vec}$" + f": {pi_vec} ops/cycle",
        xy=(inputs[0], pi_vec * 0.95),
        ha="left",
        va="top",
        color="#666",
        size=10,
    )

    # ========================= PLOT ========================= #

    # Plot each implementation
    i = 0
    lines = []
    for impl in impls:
        performances = all_performances[f"{impl['impl']}-{impl['d']}"]
        (line,) = ax.plot(
            inputs[: impl["n"] - start_n + 1],
            performances,
            c=colors[i % len(colors)],
            ls="solid",
            lw=2.5,
            marker="o",
            markersize=5,
            label=f"{impl['impl']}",
        )
        lines.append(line)
        i += 1

    ax.legend(
        handles=lines,
        handlelength=1,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(lines)),
        fontsize=10,
    )


def plot_roofline(
    all_ops: dict[str, list[int]],
    all_performances: dict[str, list[float]],
    impls: list[dict],
):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="I(n) [ops / bytes]", size=16)
    ax.yaxis.label.set(
        text="Ryzen 5600 @ 3.5 GHz; DDR4 RAM @ 3600 MT/S\n"
        + "("
        + r"$\beta$"
        + f" = {beta} bytes/cycle)"
        + "\n"
        + "P(n) [ops / cycle]",
        rotation="horizontal",
        ha="left",
        size=16,
    )
    ax.yaxis.set_label_coords(-0.06, 1.0)

    # Set scales (log-log)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)

    # ========================= TICKS ========================= #

    locator = ticker.LogLocator(base=2, subs=(1.0,), numticks=1000)
    ax.xaxis.set_major_locator(locator)

    y_ticks = [2**x for x in range(-5, 15, 2)]
    ax.yaxis.set_ticks(y_ticks)
    for y in y_ticks:
        ax.axhline(y=y, ls="-", lw=1, c="white")

    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, linestyle="-", c="white", lw=0.5, zorder=10)

    # ========================= PLOT ========================= #

    i = 0
    lines = []
    for impl in impls:
        performances = all_performances[f"{impl['impl']}-{impl['d']}"]
        ops = all_ops[f"{impl['impl']}-{impl['d']}"]
        intensities = get_intensities(impl["impl"], ops, impl["n"])
        (line,) = ax.plot(
            intensities,
            performances,
            color=colors[i % len(colors)],
            lw=2.5,
            marker="o",
            markersize=5,
            mew=1,
            label=f"{impl['impl']}-{impl['d']}",
        )
        lines.append(line)

        # Annotate first & last input size (n)
        ax.annotate(
            xy=(intensities[0], performances[0]),
            xytext=(intensities[0], performances[0] * 0.9),
            text=str(start_n),
            size=10,
            va="top",
            ha="center",
            c=colors[i % len(colors)],
        )
        ax.annotate(
            xy=(intensities[-1], performances[-1]),
            xytext=(intensities[-1], performances[-1] * 1.1),
            text=f"{impl['n']}",
            size=10,
            va="bottom",
            ha="center",
            c=colors[i % len(colors)],
        )

        i += 1

    ax.legend(
        handles=lines,
        handlelength=1,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(impls)),
        fontsize=10,
    )

    # ========================= BOUNDS ========================= #

    current_xlim = ax.get_xlim()
    start_power = np.floor(np.log2(current_xlim[0]) - 1e-9)
    end_power = np.ceil(np.log2(current_xlim[1]) + 1e-9)
    ax.set_xlim(2**start_power, 2**end_power)

    # Scalar perf bound
    ax.axhline(y=pi, lw=1.25, c="#666", ls="--", alpha=0.75)
    ax.annotate(
        xy=(2**end_power * 0.9, pi * 0.9),
        text=r"$\pi$" + f": {pi} ops/cycle",
        size=10,
        ha="right",
        va="top",
        c="#666",
    )

    # Vector perf bound
    ax.axhline(y=pi_vec, lw=1.25, c="#666", ls="--", alpha=0.75)
    ax.annotate(
        xy=(2**end_power * 0.9, pi_vec * 0.9),
        text=r"$\pi_{vec}$" + f": {pi_vec} ops/cycle",
        size=10,
        ha="right",
        va="top",
        c="#666",
    )

    # Membw bound
    p0 = (0, 0)
    p1 = (1, beta)
    angle_data = np.degrees(np.arctan2(p1[1] - p0[0], p1[0] - p0[0]))
    angle = ax.transData.transform_angles(
        np.array((angle_data,)),
        np.array([2**start_power, 2**start_power * beta]).reshape((1, 2)),
    )[0]
    ax.plot([0, pi_vec / beta], [0, pi_vec], lw=1.25, c="#666", ls="--", alpha=0.75)
    ax.annotate(
        xy=(2**start_power, 2**start_power * beta),
        xytext=(2**start_power, 0),
        text=r"$\pi_{membw}$: $P \leq \beta I$",
        size=10,
        ha="left",
        va="top",
        c="#666",
        textcoords="offset points",
        rotation=angle,
        rotation_mode="anchor",
    )


def plot_disk(all_ops: dict[str, list[int]], impls: list[dict], max_n: int):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=8)
    ax.yaxis.label.set(
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nDisk Write (bytes) / $3^n/\sqrt{n}$",
        rotation="horizontal",
        ha="left",
        size=16,
    )
    ax.yaxis.set_label_coords(-0.06, 1.0)

    # Set ticks & horizontal lines
    ax.minorticks_off()
    inputs = [x for x in range(start_n, max_n + 1)]
    ax.xaxis.set_ticks(inputs)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    # Plot each implementation
    i = 0
    lines = []
    for impl in impls:
        ops = [x for x in all_ops[f"{impl['impl']}-{impl['d']}"]]
        if any(map(lambda x: np.isnan(x), ops)):
            continue
        ops = list(x / (3**n / np.sqrt(n)) for x, n in zip(ops, inputs))
        (line,) = ax.plot(
            inputs[: impl['n'] - start_n + 1],
            ops,
            c=colors[i % len(colors)],
            ls="solid",
            marker="o",
            markersize=3,
            label=f"{impl['impl']}-{impl['d']}",
        )
        lines.append(line)
        i += 1

    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(lines)),
        fontsize=6,
    )


def plot_disk(all_ops: dict[str, list[int]], impls: list[dict], max_n: int):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=16)
    ax.yaxis.label.set(
        text="Ryzen 5600 @ 3.8 GHz; compiled with gcc 13.3.0\nDisk Write (bytes) / $3^n/\sqrt{n}$",
        rotation="horizontal",
        ha="left",
        size=8,
    )
    ax.yaxis.set_label_coords(-0.045, 1.0)

    # Set ticks & horizontal lines
    ax.minorticks_off()
    inputs = [x for x in range(start_n, max_n + 1)]
    ax.xaxis.set_ticks(inputs)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    # Plot each implementation
    i = 0
    lines = []
    for impl in impls:
        ops = [x for x in all_ops[f"{impl['impl']}-{impl['d']}"]]
        if any(map(lambda x: np.isnan(x), ops)):
            continue
        ops = list(x / (3**n / np.sqrt(n)) for x, n in zip(ops, inputs))
        (line,) = ax.plot(
            inputs[: impl['n'] - start_n + 1],
            ops,
            c=colors[i % len(colors)],
            ls="solid",
            marker="o",
            markersize=3,
            label=f"{impl['impl']}-{impl['d']}",
        )
        lines.append(line)
        i += 1

    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(lines)),
        fontsize=6,
    )


def plot_ops(all_ops: dict[str, list[int]], impls: list[dict], max_n: int):
    ax = init_plot()
    # Set labels
    ax.xaxis.label.set(text="Input Size (n)", size=16)
    ax.yaxis.label.set(
        text="Ryzen 7600 @ 3.8 GHz; compiled with gcc 13.3.0\nOperations / $n\cdot 3^n$",
        rotation="horizontal",
        ha="left",
        size=16,
    )
    ax.yaxis.set_label_coords(-0.06, 1.0)

    # Set ticks & horizontal lines
    inputs = [x for x in range(start_n, max_n + 1)]
    y_ticks = [0.25 * x for x in range(0, 9)]
    ax.xaxis.set_ticks(inputs)
    ax.yaxis.set_ticks(y_ticks)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)

    for y_tick in y_ticks:
        ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

    # Plot each implementation
    i = 0
    lines = []
    for impl in impls:
        ops = [x for x in all_ops[f"{impl['impl']}-{impl['d']}"]]
        ops = list(x / (n * 3**n) for x, n in zip(ops, inputs))
        (line,) = ax.plot(
            inputs[: impl["n"] - start_n + 1],
            ops,
            c=colors[i % len(colors)],
            ls="solid",
            marker="o",
            markersize=3,
            label=f"{impl['impl']}-{impl['d']}",
        )
        lines.append(line)
        i += 1

    ax.legend(
        handles=lines,
        loc="upper center",
        facecolor="none",
        edgecolor="none",
        ncol=get_plot_cols(len(lines)),
        fontsize=10,
    )


def save_plot(plot_type, name):
    file_name = f"plot_{name}_{plot_type}.png"
    plt.savefig(
        f"out/{file_name}",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.show()
    plt.close()
    print(f"Generated {plot_type} plot ({bold(file_name)})")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process inputs with optional flags",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  plotter.py -s 420 -i 10 -o my_plot impl1 -n 20 impl2 -d 0.8 -n 25 impl3""",
    )

    # Global flags
    parser.add_argument(
        "-a",
        "--async",
        dest="run_async",
        action="store_true",
        default=False,
        help="Running each implementation on different cores asynchronously (not recommended)",
    )
    parser.add_argument(
        "-i",
        "--iteration",
        dest="iter",
        default=5,
        help="Iteration of runs used to take the median (default to 5)",
    )
    parser.add_argument(
        "-N",
        "--default_n",
        dest="default_n",
        default=16,
        help="Default input size (default to 16)",
    )
    parser.add_argument(
        "-D",
        "--default_d",
        dest="default_d",
        default=0.5,
        help="Default density (default to 0.5)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        default=curr_date,
        help="Output file name (default to current date & time)",
    )
    parser.add_argument(
        "-s",
        "--seed",
        dest="seed",
        default=randbelow(1_000_000),
        help=f"Seed for {bold('ALL')} runs",
    )
    parser.add_argument(
        "-t",
        "--type",
        dest="plot_type",
        default="all",
        choices=("all", "ops", "runtime", "performance", "roofline"),
    )

    # Impls and their flags (handled manually)
    parser.add_argument(
        "impls",
        help="Implementations with optional -n/-d flags",
        action="store_true",
    )

    parser.add_argument(
        "--lt",
        "--load-timings",
        dest="load_timings_file",
        default=None,
        help="Load timing data from a JSON file instead of running implementations",
    )

    parser.add_argument(
        "--lo",
        "--load-operations",
        dest="load_operations_file",
        default=None,
        help="Load operations data from a JSON file instead of running implementations",
    )

    args, unknown_args = parser.parse_known_args()
    default_n = int(args.default_n)
    default_d = float(args.default_d)

    # Process inputs and their flags
    processed_impls = []
    curr = {}
    i = 0

    while i < len(unknown_args):
        item = unknown_args[i]

        # Skip global flags already handled by argparse
        if item.startswith("-") and item not in ["-n", "-d"]:
            i += 1
            continue

        if item == "-n" or item == "--max_n":
            if i + 1 >= len(unknown_args):
                parser.error("missing value for -n")
            curr["n"] = int(unknown_args[i + 1])
            i += 2
        elif item == "-d" or item == "density":
            if i + 1 >= len(unknown_args):
                parser.error("missing value for -d")
            curr["d"] = float(unknown_args[i + 1])
            i += 2
        else:
            curr["impl"] = item

            # Default values
            if "n" not in curr:
                curr["n"] = default_n
            if "d" not in curr:
                curr["d"] = default_d

            processed_impls.append(curr.copy())
            curr.clear()
            i += 1

    return args, processed_impls


if __name__ == "__main__":
    curr_date = datetime.now().strftime("%m-%d_%H:%M")
    args, impls = parse_args()

    run_async = bool(args.run_async)
    iter = int(args.iter)
    output = str(args.output)
    seed = int(args.seed)
    plot_type = str(args.plot_type)
    load_timings_file = args.load_timings_file
    load_operations_file = args.load_operations_file
    run_binary = not (load_timings_file or load_operations_file)
    N = int( args.default_n )

    if load_timings_file:
        print(f"Loading timings from {bold(load_timings_file)}")
        timings = load_data(load_timings_file)
        impls = [{"impl": k.split(
            "-")[0], "n": len(v)-1, "d": float(k.split("-")[1])} for k, v in timings.items()]
        print(impls)
    if load_operations_file:
        print(f"Loading operations from {bold(load_operations_file)}")
        ops = load_data(load_operations_file)
        impls = [{"impl": k.split(
            "-")[0], "n": len(v)-1, "d": float(k.split("-")[1])} for k, v in timings.items()]
        print(impls)

    runtimes = {}
    cycles = {}
    performances = {}
    gen_runtime = False
    gen_performance = False
    gen_roofline = False
    gen_ops = False

    os.makedirs("out", exist_ok=True)
    match plot_type:
        case "all":
            if run_binary:
                ops = get_ops(impls, seed, iter)
                timings = get_timings(impls, seed, iter)

            runtimes = get_runtimes(timings)
            cycles = get_cycles(timings)
            performances = get_performances(ops, timings)
            gen_runtime = True
            gen_performance = True
            gen_roofline = True
            gen_ops = True

        case "ops":
            if run_binary:
                ops = get_ops(impls, seed, iter)
            gen_ops = True

        case "runtime":
            if run_binary:
                timings = get_timings(impls, seed, iter)
            runtimes = get_runtimes(timings)
            gen_runtime = True

        case "performance":
            if run_binary:
                ops = get_ops(impls, seed, iter)
                timings = get_timings(impls, seed, iter)
            performances = get_performances(ops, timings)
            gen_performance = True

        case "roofline":
            if run_binary:
                ops = get_ops(impls, seed, iter)
                timings = get_timings(impls, seed, iter)
            performances = get_performances(ops, timings)
            gen_roofline = True

        case _:
            print(
                "Plot type must be either 'all', 'ops', 'runtime', 'performance', or 'roofline'"
            )
            exit(1)

    # if ops:
    #     save_data(ops, "ops", output)
    # if timings:
    #     save_data(timings, "timings", output)

    max_n = max(impls, key=lambda impl: impl["n"])["n"]
    if gen_ops:
        plot_ops(ops, impls, max_n)
        save_plot("ops", output)
    if gen_runtime:
        plot_runtime(runtimes, impls, max_n)
        save_plot("runtime", output)
    if gen_performance:
        plot_performance(performances, impls, max_n)
        save_plot("performance", output)
    if gen_roofline:
        plot_roofline(ops, performances, impls)
        save_plot("roofline", output)

    if False:
        plot_disk(disk_usage, impls, max_n)
        save_plot("disk", output)

    print("Exiting script...")
