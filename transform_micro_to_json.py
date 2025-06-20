import re
from collections import defaultdict
import json

with open("out/microbenchmark_cost_output.txt", "r") as file:
    input_cost = file.read()
with open("out/microbenchmark_output.txt", "r") as file:
    input_cycles = file.read()

operations = defaultdict(list)
cycles = defaultdict(list)

# Regular expressions
step_re = re.compile(r"Implicant Step \[dash position (\d+)\]")
opt_re = re.compile(r"Opt\((.*?)\): (\d+)ns")
operations_base_re = re.compile(r"Operations base: (\d+)")
operations_opt_re = re.compile(r"Operations opt: (\d+)")
cycles_base_re = re.compile(r"Cycles base: (\d+)")
cycles_opt_re = re.compile(r"Cycles opt: (\d+)")
pattern_base = re.compile(r"Base: (\d+)ns")

# Current group key
current_opt = None
opt_ns = None
base_ns = None
dash_position = None
operations_base = None
cycles_base = None

for line in input_cost.splitlines():
    step_match = step_re.search(line)
    if step_match:
        dash_position = step_match.group(1)
        continue  # dash position line — skip

    opt_match = opt_re.search(line)
    if opt_match:
        current_opt = opt_match.group(1)
        continue
    if base_opt_match := operations_base_re.search(line):
        operations_base = int(base_opt_match.group(1))
        continue

    ops_match = operations_opt_re.search(line)
    if ops_match and current_opt:
        operations_opt = int(ops_match.group(1))
        if current_opt.startswith("merge"):
            prefix = "implicant "
        else:
            prefix = "maximal "
        operations[prefix+"optimized-1.0"].append((operations_opt))
        operations[prefix+"base-1.0"].append((operations_base))


for line in input_cycles.splitlines():
    step_match = step_re.search(line)
    if step_match:
        dash_position = step_match.group(1)
    elif base_match := pattern_base.search(line):
        base_ns = int(base_match.group(1))
    elif opt_match := opt_re.search(line):
        current_opt = opt_match.group(1)
        opt_ns = int(opt_match.group(2))
    elif cycles_base_match := cycles_base_re.search(line):
        cycles_base = int(cycles_base_match.group(1))
    elif cycles_opt_match := cycles_opt_re.search(line):
        cycles_opt = int(cycles_opt_match.group(1))
        if current_opt.startswith("merge"):
            prefix = "implicant "
        else:
            prefix = "maximal "
        cycles[prefix+"optimized-1.0"].append((cycles_opt, opt_ns))
        cycles[prefix+"base-1.0"].append((cycles_base, base_ns))


# Output as JSON
with open("out/microbenchmark_timings.json", "w") as file:
    json.dump(cycles, file, indent=2)
with open("out/microbenchmark_operations.json", "w") as file:
    json.dump(operations, file, indent=2)
