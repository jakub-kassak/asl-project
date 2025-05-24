import matplotlib.pyplot as plt
import re
from collections import defaultdict

# Input data
data_before_7_yannik = """
======== Implicant Step [dash position 0] ========
Base: 28862100ns
Opt(merge_bit_low1): 569200ns
======== Implicant Step [dash position 1] ========
Base: 27032100ns
Opt(merge_bit_low1): 506100ns
======== Implicant Step [dash position 2] ========
Base: 24158500ns
Opt(merge_bit_low1): 497900ns
======== Implicant Step [dash position 3] ========
Base: 22153600ns
Opt(merge_bit_low3): 42200ns
======== Implicant Step [dash position 4] ========
Base: 21983300ns
Opt(merge_bit_low3): 41100ns
======== Implicant Step [dash position 5] ========
Base: 21714500ns
Opt(merge_bit_low3): 42200ns
======== Implicant Step [dash position 6] ========
Base: 21831800ns
Opt(merge_bit_low3): 45400ns
======== Implicant Step [dash position 7] ========
Base: 21786200ns
Opt(Base): 21415300ns
======== Implicant Step [dash position 8] ========
Base: 22344900ns
Opt(merge_bit_high): 30600ns
======== Implicant Step [dash position 9] ========
Base: 21919500ns
Opt(merge_bit_high): 26700ns
======== Implicant Step [dash position 10] ========
Base: 22721600ns
Opt(merge_bit_high): 26400ns
======== Implicant Step [dash position 11] ========
Base: 22139600ns
Opt(merge_bit_high): 27900ns
======== Implicant Step [dash position 12] ========
Base: 22641400ns
Opt(merge_bit_high): 42400ns
======== Implicant Step [dash position 13] ========
Base: 23349000ns
Opt(merge_bit_high): 28000ns
======== Implicant Step [dash position 14] ========
Base: 24164000ns
Opt(merge_bit_high): 29300ns
======== Implicant Step [dash position 15] ========
Base: 24665800ns
Opt(merge_bit_high): 31000ns
======== Implicant Step [dash position 16] ========
Base: 25434800ns
Opt(merge_bit_high): 25500ns
======== Implicant Step [dash position 17] ========
Base: 25301100ns
Opt(merge_bit_high): 25400ns
======== Implicant Step [dash position 18] ========
Base: 25274000ns
Opt(merge_bit_high): 27500ns
======== Implicant Step [dash position 19] ========
Base: 26680200ns
Opt(merge_bit_high): 32800ns
======== Implicant Step [dash position 20] ========
Base: 25000900ns
Opt(merge_bit_high): 26300ns
======== Implicant Step [dash position 21] ========
Base: 25668400ns
Opt(merge_bit_high): 26500ns
"""

data_before_7_soup = """
======== Implicant Step [dash position 0] ========
Base: 8394032ns
Opt(merge_bit_low1): 262008ns
======== Implicant Step [dash position 1] ========
Base: 8423581ns
Opt(merge_bit_low1): 263268ns
======== Implicant Step [dash position 2] ========
Base: 8636625ns
Opt(merge_bit_low1): 268866ns
======== Implicant Step [dash position 3] ========
Base: 8512596ns
Opt(merge_bit_low3): 13855ns
======== Implicant Step [dash position 4] ========
Base: 8481690ns
Opt(merge_bit_low3): 11961ns
======== Implicant Step [dash position 5] ========
Base: 8455053ns
Opt(merge_bit_low3): 10977ns
======== Implicant Step [dash position 6] ========
Base: 8506226ns
Opt(merge_bit_low3): 11184ns
======== Implicant Step [dash position 7] ========
Base: 8537812ns
Opt(Base): 8598996ns
======== Implicant Step [dash position 8] ========
Base: 8442193ns
Opt(merge_bit_high): 9420ns
======== Implicant Step [dash position 9] ========
Base: 8424746ns
Opt(merge_bit_high): 8193ns
======== Implicant Step [dash position 10] ========
Base: 8482930ns
Opt(merge_bit_high): 8079ns
======== Implicant Step [dash position 11] ========
Base: 8488381ns
Opt(merge_bit_high): 8332ns
======== Implicant Step [dash position 12] ========
Base: 8899168ns
Opt(merge_bit_high): 9295ns
======== Implicant Step [dash position 13] ========
Base: 9141013ns
Opt(merge_bit_high): 10272ns
======== Implicant Step [dash position 14] ========
Base: 9017006ns
Opt(merge_bit_high): 10444ns
======== Implicant Step [dash position 15] ========
Base: 9126899ns
Opt(merge_bit_high): 8889ns
======== Implicant Step [dash position 16] ========
Base: 8989062ns
Opt(merge_bit_high): 9006ns
======== Implicant Step [dash position 17] ========
Base: 9052013ns
Opt(merge_bit_high): 8778ns
======== Implicant Step [dash position 18] ========
Base: 9024453ns
Opt(merge_bit_high): 8066ns
======== Implicant Step [dash position 19] ========
Base: 9072278ns
Opt(merge_bit_high): 7718ns
======== Implicant Step [dash position 20] ========
Base: 9183429ns
Opt(merge_bit_high): 8232ns
======== Implicant Step [dash position 21] ========
Base: 9190086ns
Opt(merge_bit_high): 7966ns
"""

data_after_7 = """
======== Implicant Step [dash position 0] ========
Base: 9060754ns
Opt(merge_bit_low1): 70757ns
======== Implicant Step [dash position 1] ========
Base: 9123157ns
Opt(merge_bit_low1): 66705ns
======== Implicant Step [dash position 2] ========
Base: 9091263ns
Opt(merge_bit_low1): 68079ns
======== Implicant Step [dash position 3] ========
Base: 9171874ns
Opt(merge_bit_low3): 15645ns
======== Implicant Step [dash position 4] ========
Base: 9382192ns
Opt(merge_bit_low3): 16716ns
======== Implicant Step [dash position 5] ========
Base: 9200744ns
Opt(merge_bit_low3): 13852ns
======== Implicant Step [dash position 6] ========
Base: 8944032ns
Opt(merge_bit_low3): 13599ns
======== Implicant Step [dash position 7] ========
Base: 8639135ns
Opt(merge_bit_low7): 9152ns
======== Implicant Step [dash position 8] ========
Base: 8595488ns
Opt(merge_bit_high): 10910ns
======== Implicant Step [dash position 9] ========
Base: 8621322ns
Opt(merge_bit_high): 9988ns
======== Implicant Step [dash position 10] ========
Base: 8677668ns
Opt(merge_bit_high): 9270ns
======== Implicant Step [dash position 11] ========
Base: 8626120ns
Opt(merge_bit_high): 9093ns
======== Implicant Step [dash position 12] ========
Base: 8723936ns
Opt(merge_bit_high): 12371ns
======== Implicant Step [dash position 13] ========
Base: 8748331ns
Opt(merge_bit_high): 12189ns
======== Implicant Step [dash position 14] ========
Base: 8843201ns
Opt(merge_bit_high): 12092ns
======== Implicant Step [dash position 15] ========
Base: 9553865ns
Opt(merge_bit_high): 11800ns
======== Implicant Step [dash position 16] ========
Base: 9670727ns
Opt(merge_bit_high): 9851ns
======== Implicant Step [dash position 17] ========
Base: 9404103ns
Opt(merge_bit_high): 11174ns
======== Implicant Step [dash position 18] ========
Base: 9290702ns
Opt(merge_bit_high): 10850ns
======== Implicant Step [dash position 19] ========
Base: 9210918ns
Opt(merge_bit_high): 9336ns
======== Implicant Step [dash position 20] ========
Base: 9194428ns
Opt(merge_bit_high): 9222ns
======== Implicant Step [dash position 21] ========
Base: 9165956ns
Opt(merge_bit_high): 9847ns
"""

data_max = """
======== Maximal Step [dash position 1] ========
Base: 168289200ns
Opt(u8): 15987100ns
======== Maximal Step [dash position 2] ========
Base: 167310800ns
Opt(u64): 4092500ns
======== Maximal Step [dash position 3] ========
Base: 176930300ns
Opt(u256): 434300ns
"""

# Parse data
pattern_step = re.compile(r"dash position (\d+)")
pattern_base = re.compile(r"Base: (\d+)ns")
pattern_opt = re.compile(r"Opt\((.*?)\): (\d+)ns")

steps = []
lines = (
    data_before_7_soup.strip().splitlines()
)  # change this to your data -> TODO: support input from microbenchmark?
i = 0
while i < len(lines):
    if match := pattern_step.search(lines[i]):
        dash = int(match.group(1))
        base = int(pattern_base.search(lines[i + 1]).group(1))
        opt_match = pattern_opt.search(lines[i + 2])
        opt_name = opt_match.group(1)
        opt_time = int(opt_match.group(2))
        steps.append((dash, base, opt_name, opt_time))
        i += 3
    else:
        i += 1

# Prepare plotting data
positions = [s[0] for s in steps]
bar_width = 0.35
x = [p for p in positions]
base_times = [s[1] for s in steps]
opt_times = [s[3] for s in steps]
opt_labels = [s[2] for s in steps]

# Plotting
plt.rcParams["font.family"] = "Ubuntu Mono"
fig, ax = plt.subplots(figsize=(14, 6))
ax.set_facecolor((0.9, 0.9, 0.9))
ax.spines["top"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(False)

# Bar positions
base_xs = [p - bar_width / 2 for p in x]
opt_xs = [p + bar_width / 2 for p in x]

# Colors
# old_colors = ["#4e518b", "#187452", "#eca301", "#c87f89", "navy", "darkmagenta"]
colors = ["#187452", "#eca301", "#c87f89", "#4e518b", "navy", "darkmagenta"]
grey = "#7d7f7c"
opt_color_map = {
    label: colors[i % len(colors)] for i, label in enumerate(sorted(set(opt_labels)))
}
opt_bar_colors = [opt_color_map[label] for label in opt_labels]


# Log scale
ax.set_yscale("log")
ax.minorticks_off()
ax.set_ylabel("Time (ns, log scale)")
ax.set_xlabel("Dash Position")
ax.set_title("Base vs Optimized Time per Implicant Step (log scale)")

# Ticks and labels
ax.set_xticks(x)
ax.set_xticklabels([str(p) for p in x], rotation=0)
# ax.set_xticklabels(["8", "64", "256"], rotation=0)
y_ticks = [10**x for x in range(5, 9)]
plt.yticks(ticks=y_ticks)
for y_tick in y_ticks:
    plt.axhline(y=y_tick, color="white", linestyle="-", linewidth=0.5, zorder=0)

# Bars
ax.bar(base_xs, base_times, width=bar_width, color=grey, label="Base")
ax.bar(
    opt_xs,
    opt_times,
    width=bar_width,
    color=opt_bar_colors,
    label="Opt",
    # edgecolor="black",
)

# Custom legend
handles = [plt.Rectangle((0, 0), 1, 1, color=grey, label="Base")]
used = set()
for label, color in opt_color_map.items():
    if label not in used:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color, label=f"Opt({label})"))
        used.add(label)

ax.legend(
    handles=handles,
    loc="upper center",
    ncol=len(handles),
    facecolor="none",
    edgecolor="none",
)

plt.show()

plt.savefig(
    f"out/plot_band_analysis_old_soup_pc.png",
    format="png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.2,
)
