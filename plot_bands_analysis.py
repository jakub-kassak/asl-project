import matplotlib.pyplot as plt
import re
from collections import defaultdict

# Input data
data_before_7_soup = """
======== Implicant Step [dash position 0] ========
Base: 4114259ns
Opt(merge_bit_low0): 25785ns
Speedup: 159
======== Implicant Step [dash position 1] ========
Base: 3715532ns
Opt(merge_bit_low1): 20038ns
Speedup: 185
======== Implicant Step [dash position 2] ========
Base: 4113713ns
Opt(merge_bit_low2): 14967ns
Speedup: 274
======== Implicant Step [dash position 3] ========
Base: 3616164ns
Opt(merge_bit_low3): 10161ns
Speedup: 355
======== Implicant Step [dash position 4] ========
Base: 3699050ns
Opt(merge_bit_low3): 10912ns
Speedup: 338
======== Implicant Step [dash position 5] ========
Base: 3609230ns
Opt(merge_bit_low3): 10845ns
Speedup: 332
======== Implicant Step [dash position 6] ========
Base: 3739921ns
Opt(merge_bit_low3): 11164ns
Speedup: 334
======== Implicant Step [dash position 7] ========
Base: 3522200ns
Opt(merge_bit_low7): 10607ns
Speedup: 332
======== Implicant Step [dash position 8] ========
Base: 3745880ns
Opt(merge_bit_high): 11051ns
Speedup: 338
======== Implicant Step [dash position 9] ========
Base: 3583673ns
Opt(merge_bit_high): 9147ns
Speedup: 391
======== Implicant Step [dash position 10] ========
Base: 3747700ns
Opt(merge_bit_high): 10174ns
Speedup: 368
======== Implicant Step [dash position 11] ========
Base: 3971177ns
Opt(merge_bit_high): 8829ns
Speedup: 449
======== Implicant Step [dash position 12] ========
Base: 3802199ns
Opt(merge_bit_high): 10934ns
Speedup: 347
======== Implicant Step [dash position 13] ========
Base: 3800225ns
Opt(merge_bit_high): 11651ns
Speedup: 326
======== Implicant Step [dash position 14] ========
Base: 3703108ns
Opt(merge_bit_high): 11161ns
Speedup: 331
======== Implicant Step [dash position 15] ========
Base: 3699186ns
Opt(merge_bit_high): 10134ns
Speedup: 365
======== Implicant Step [dash position 16] ========
Base: 3479760ns
Opt(merge_bit_high): 9096ns
Speedup: 382
======== Implicant Step [dash position 17] ========
Base: 3700635ns
Opt(merge_bit_high): 9814ns
Speedup: 377
======== Implicant Step [dash position 18] ========
Base: 3702865ns
Opt(merge_bit_high): 9099ns
Speedup: 406
======== Implicant Step [dash position 19] ========
Base: 3575954ns
Opt(merge_bit_high): 9168ns
Speedup: 390
======== Implicant Step [dash position 20] ========
Base: 3630521ns
Opt(merge_bit_high): 8672ns
Speedup: 418
======== Implicant Step [dash position 21] ========
Base: 3718187ns
Opt(merge_bit_high): 9551ns
Speedup: 389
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
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color, label=f"{label[10:]}"))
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
