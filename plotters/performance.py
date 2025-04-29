import matplotlib.pyplot as plt
from subprocess import Popen, PIPE
from statistics import median

# Constants
MAX_FREQ = 4.4

acc = [2, 4, 8]
base_arr = []
opt_arr = {}
for x in acc:
    opt_arr[x] = []

max_p = -1
max_k = 1
max_n = 2**6
n = [2**x for x in range(6, 23)]
y_ticks = [0.5 * x for x in range(13)]

arr = []
for m in n:
    num_flops = 3 * m

    for _ in range(30):
        p = Popen(["./comp", str(m)], stdout=PIPE, stderr=PIPE)
        stdout, stderr = p.communicate()
        arr.append(float(stdout))
        p.terminate()
    avg = median(arr)
    res = num_flops / (avg * MAX_FREQ)
    base_arr.append(res)
    arr.clear()

    for x in acc:
        for _ in range(30):
            p = Popen([f"./comp-opt-{x}", str(m)], stdout=PIPE, stderr=PIPE)
            stdout, stderr = p.communicate()
            arr.append(float(stdout))
            p.terminate()
        avg = median(arr)
        res = num_flops / (avg * MAX_FREQ)
        opt_arr[x].append(res)
        arr.clear()

        if res > max_p:
            max_p = res
            max_k = x
            max_n = m

# Temp
# base_arr = [0.85 for _ in range(6, 24)]
# opt_arr = [0.95 for _ in range(6, 24)]

print(f"max f/c = {max_p} flops / cycle at n = {max_n} with {max_k} accumulators")

# Set font
plt.rcParams["font.family"] = "Gill Sans"

# Init (sub)graph
ax = plt.subplot()
ax.set_facecolor((0.9, 0.9, 0.9))
ax.spines["top"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(False)

# Set labels
ax.xaxis.label.set(text="Input Size")
ax.yaxis.label.set(
    text="Apple M4 (10 cores) @ 4.4 GHz; compiled with clang-1600.0.26.6\nPerformance (F/C)",
    rotation="horizontal",
    ha="left",
)
ax.yaxis.set_label_coords(-0.065, 1.0)

# Set ticks & horizontal lines
ax.set_xscale("log", base=2)
ax.xaxis.set_ticks(n)
ax.yaxis.set_ticks(y_ticks)

for y_tick in y_ticks:
    ax.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5)

# Theoretical Upperbound
ax.axhline(y=0.75, c="black", ls="--", lw=0.8)
ax.annotate(
    "Theoretical Upper Bound",
    xy=(n[5], 0.75),
    xytext=(n[5], 0.75 - 0.25),
    ha="left",
    color="black",
)

# Plot graph
ax.plot(n, base_arr, c="darkblue", ls="solid", marker="o")
ax.annotate(
    "Baseline",
    xy=(n[5], base_arr[-1]),
    xytext=(n[5], base_arr[-1] + 0.15),
    ha="left",
    color="darkblue",
)

colors = {}
colors[2] = (0.3, 0.3, 0.3)
colors[4] = (0.3, 0.3, 0.3)
colors[8] = "darkred"
for x in acc:
    ax.plot(n, opt_arr[x], c=colors[x], ls="solid", marker="o")
    ax.annotate(
        f"{x} Accumulators",
        xy=(n[5], opt_arr[x][6]),
        xytext=(n[5], opt_arr[x][6] + 0.15),
        color=colors[x],
        ha="left",
    )

# Save plot
plt.savefig("performance_plot.png", format="png", dpi=1200, bbox_inches="tight", pad_inches=0.2)
plt.show()
