#!/usr/bin/env python

# ========================================================================
# Scans for all available solver implementations. For each one, produces
# several targets with different funtionalities (measuring time, op cost,
# correctness, ...). Puts all these targets into one generated makefile.
# ========================================================================
import os
import re
import sys

IMPL_DIRS = ["sparse", "dense"]
REL_HEADER_DIR = "../header/"
CONV_DIR = "conv"
SRC_DIR = "."
MAKEFILE_PATH = "build/Makefile"


# Returns a list of tuples (solver_name, conv_name).
# For each tuple, there is a file solver_${solver_name}.c that should be
# used with conv_${conv_name}.cpp
def find_solvers(impl_dirs):
    solver_filename_regex = re.compile(r"^solver_(?P<solver>\w+)\.(?P<extension>c(pp)?)$")
    include_directive_regex = re.compile(r'#include\s+".*solver_(?P<conv>\w+)\.h(pp)?"')
    solvers = []
    for impl_dir in impl_dirs:
        for fname in os.listdir(impl_dir):
            m = solver_filename_regex.match(fname)
            if not m:
                continue
            solver = m.group("solver")
            conv = None
            extension = m.group('extension')
            path = os.path.join(impl_dir, fname)
            with open(path, "r") as f:
                for line in f:
                    im = include_directive_regex.search(line)
                    if im:
                        conv = im.group("conv")
                        break
            if conv:
                solvers.append((impl_dir, solver, conv, extension))
            else:
                sys.stderr.write(f"Warning: no recognizable #include in {fname}\n")
    return solvers


def write_makefile(solvers, conv_dir, src_dir, makefile_path):
    out_dir = os.path.dirname(os.path.abspath(makefile_path))
    rel_impl = lambda impl_dir: os.path.relpath(os.path.abspath(impl_dir), out_dir)
    rel_conv = os.path.relpath(os.path.abspath(conv_dir), out_dir)
    rel_src = os.path.relpath(os.path.abspath(src_dir), out_dir)

    # Ensure output directory exists
    dirpath = os.path.dirname(makefile_path)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath)

    with open(makefile_path, "w") as mkf:
        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# AUTO-GENERATED MAKEFILE -- DO NOT EDIT DIRECTLY\n")
        mkf.write("# Edit gen_makefile.py and re-run it to regenerate.\n")
        mkf.write(
            "# ========================================================================\n\n"
        )

        mkf.write("CC = gcc\n")
        mkf.write("CXX = g++\n")
        mkf.write("CFLAGS = -O3\n")
        mkf.write("COST_FLAGS = -DCOST_ANALYSIS\n")
        mkf.write("MMRY_FLAGS = -DMEMORY_ANALYSIS\n")
        mkf.write("CXXFLAGS = -std=c++20\n")
        mkf.write(f"SRC_DIR := {rel_src}\n\n")

        mkf.write(".PHONY: all clean\n\n")

        targets = []
        for _, s, _, _ in solvers:
            targets += [f"correctness_{s}", f"timing_{s}", f"cost_{s}"]
        mkf.write(f"all: {' '.join(targets)}\n\n")

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Shared C++ object files\n")
        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("GEN_OBJ := generator.o\n")
        mkf.write("CORR_OBJ := correctness.o\n")
        mkf.write("TIME_MEAS_OBJ := measure_time.o\n")
        mkf.write("COST_MEAS_OBJ := measure_cost.o\n\n")
        mkf.write("MMRY_MEAS_OBJ := measure_mmry.o\n\n")

        mkf.write("$(GEN_OBJ): $(SRC_DIR)/generator.cpp\n")
        mkf.write("\t$(CXX) $(CXXFLAGS) -c $< -o $@\n\n")
        mkf.write("$(CORR_OBJ): $(SRC_DIR)/correctness.cpp $(GEN_OBJ)\n")
        mkf.write("\t$(CXX) $(CXXFLAGS) -c $< -o $@\n\n")
        mkf.write("$(TIME_MEAS_OBJ): $(SRC_DIR)/measure.cpp $(GEN_OBJ)\n")
        mkf.write("\t$(CXX) $(CXXFLAGS) -c $< -o $@\n\n")
        mkf.write("$(COST_MEAS_OBJ): $(SRC_DIR)/measure.cpp $(GEN_OBJ)\n")
        mkf.write("\t$(CXX) $(CXXFLAGS) $(COST_FLAGS) -c $< -o $@\n\n")
        mkf.write("$(MMRY_MEAS_OBJ): $(SRC_DIR)/measure.cpp $(GEN_OBJ) ../memory.h\n")
        mkf.write("\t$(CXX) $(CXXFLAGS) $(MMRY_FLAGS) -c $< -o $@\n\n")

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Solver object files\n")
        mkf.write(
            "# ========================================================================\n"
        )
        for impl_dir, solver, _, extension in solvers:
            src = os.path.join(rel_impl(impl_dir), f"solver_{solver}.{extension}")
            compiler = "$(CXX)" if extension == "cpp" else "$(CC)"
            mkf.write(f"solver_{solver}.o: {src}\n")
            mkf.write(f"\t{compiler} $(CFLAGS) $< -c -o $@\n")
            mkf.write(f"cost_solver_{solver}.o: {src}\n")
            mkf.write(f"\t{compiler} $(CFLAGS) $(COST_FLAGS) $< -c -o $@\n")
            mkf.write(f"mmry_solver_{solver}.o: {src} ../memory.h\n")
            mkf.write(f"\t{compiler} $(CFLAGS) $(MMRY_FLAGS) $< -c -o $@\n")

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Correctness executables\n")
        mkf.write(
            "# ========================================================================\n"
        )
        for _, solver, conv, _ in solvers:
            conv_src = os.path.join(rel_conv, f"conv_{conv}.cpp")
            mkf.write(
                f"correctness_{solver}: $(CORR_OBJ) $(GEN_OBJ) solver_{solver}.o {conv_src}\n"
            )
            mkf.write(
                f"\t$(CXX) $(CXXFLAGS) $(CORR_OBJ) $(GEN_OBJ) solver_{solver}.o {conv_src} -o $@\n\n"
            )

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Timing executables\n")
        mkf.write(
            "# ========================================================================\n"
        )
        for _, solver, conv, _ in solvers:
            conv_src = os.path.join(rel_conv, f"conv_{conv}.cpp")
            mkf.write(
                f"timing_{solver}: $(TIME_MEAS_OBJ) $(GEN_OBJ) solver_{solver}.o {conv_src}\n"
            )
            mkf.write(
                f"\t$(CXX) $(CXXFLAGS) $(TIME_MEAS_OBJ) $(GEN_OBJ) solver_{solver}.o {conv_src} -o $@\n\n"
            )

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Cost executables\n")
        mkf.write(
            "# ========================================================================\n"
        )
        for _, solver, conv, _ in solvers:
            conv_src = os.path.join(rel_conv, f"conv_{conv}.cpp")
            mkf.write(
                f"cost_{solver}: $(COST_MEAS_OBJ) $(GEN_OBJ) cost_solver_{solver}.o {conv_src}\n"
            )
            mkf.write(
                f"\t$(CXX) $(CXXFLAGS) $(COST_FLAGS) $(COST_MEAS_OBJ) $(GEN_OBJ) cost_solver_{solver}.o {conv_src} -o $@\n\n"
            )

        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# Memory access executables\n")
        mkf.write(
            "# ========================================================================\n"
        )
        for _, solver, conv, _ in solvers:
            conv_src = os.path.join(rel_conv, f"conv_{conv}.cpp")
            mkf.write(
                f"memory_{solver}: $(MMRY_MEAS_OBJ) $(GEN_OBJ) mmry_solver_{solver}.o {conv_src}\n"
            )
            mkf.write(
                f"\t$(CXX) $(CXXFLAGS) $(MMRY_FLAGS) $(MMRY_MEAS_OBJ) $(GEN_OBJ) mmry_solver_{solver}.o {conv_src} -o $@\n\n"
            )

        mkf.write(
            "# ------------------------------------------------------------------------\n"
        )
        mkf.write("# Clean\n")
        mkf.write(
            "# ------------------------------------------------------------------------\n"
        )
        all_objs = [f"solver_{s}.o" for _, s, _, _ in solvers] + [
            f"cost_solver_{s}.o" for _, s, _, _ in solvers
        ] + [
            f"mmry_solver_{s}.o" for _, s, _, _ in solvers
        ]
        mkf.write("clean:\n")
        mkf.write(
            f"\trm -f $(GEN_OBJ) $(CORR_OBJ) $(TIME_MEAS_OBJ) $(COST_MEAS_OBJ) $(MMRY_MEAS_OBJ) {' '.join(all_objs)} {' '.join(targets)}\n"
        )

    print(f"Wrote Makefile to {makefile_path} with {len(solvers)} solvers.")


def main():
    solvers = find_solvers(IMPL_DIRS)
    write_makefile(solvers, CONV_DIR, SRC_DIR, MAKEFILE_PATH)


if __name__ == "__main__":
    main()
