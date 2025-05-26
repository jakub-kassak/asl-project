#!/usr/bin/env python

# ========================================================================
# Scans for all available solver implementations in multiple directories.
# For each solver, produces targets for correctness, timing, cost, and memory
# analysis. Generates release builds in build/ and debug builds in build/debug/.
# ========================================================================
import os
import re
import sys
import argparse

from pathlib import Path
import stat

IMPL_DIRS = ["sparse", "dense"]
REL_HEADER_DIR = "../header/"
CONV_DIR = "conv"
SRC_DIR = "."
MAKEFILE_PATH = "build/Makefile"
TESTER_PATH = "test_all.sh"


# Returns a list of tuples (impl_dir, solver_name, conv_name, extension, flags).
def find_solvers(impl_dirs):
    solver_filename_regex = re.compile(
        r"^solver_(?P<solver>\w+)\.(?P<extension>c(pp)?)$"
    )
    include_directive_regex = re.compile(r'#include\s+".*solver_(?P<conv>\w+)\.h(pp)?"')
    compile_flags_regex = re.compile(r"COMPILE_FLAGS\((?P<flags>[^)]*)\)")
    do_not_compile_directive_regex = re.compile(r"build directive: DO NOT COMPILE")
    solvers = []
    for impl_dir in impl_dirs:
        for fname in os.listdir(impl_dir):
            m = solver_filename_regex.match(fname)
            if not m:
                continue
            solver = m.group("solver")
            extension = m.group("extension")
            conv = None
            flags = ""
            path = os.path.join(impl_dir, fname)
            do_not_compile = False
            with open(path, "r") as f:
                for line in f:
                    im = do_not_compile_directive_regex.search(line)
                    if im:
                        do_not_compile = True
                        break
            if do_not_compile:
                sys.stderr.write(
                    f'Skipping {fname} (marked as "DO NOT COMPILE" -> check the source file)\n'
                )
                continue
            with open(path, "r") as f:
                for line in f:
                    im = include_directive_regex.search(line)
                    if im:
                        conv = im.group("conv")
                        break
            with open(path, "r") as f:
                for line in f:
                    im = compile_flags_regex.search(line)
                    if im:
                        flags = im.group("flags")
                        break

            if conv:
                solvers.append((impl_dir, solver, conv, extension, flags))
            else:
                sys.stderr.write(f"Warning: no recognizable #include in {fname}\n")
    return solvers


def write_makefile(
    solvers, conv_dir, src_dir, makefile_path, tester_path, conservative_architecture
):
    out_dir = os.path.dirname(os.path.abspath(makefile_path))

    def rel_impl(impl_dir):
        return os.path.relpath(os.path.abspath(impl_dir), out_dir)

    rel_conv = os.path.relpath(os.path.abspath(conv_dir), out_dir)
    rel_src = os.path.relpath(os.path.abspath(src_dir), out_dir)

    # Ensure output directory exists
    dirpath = os.path.dirname(makefile_path)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath)

    rel_correctness = os.path.relpath(
        out_dir, os.path.dirname(os.path.abspath(tester_path))
    )

    with open(makefile_path, "w") as mkf, open(tester_path, "w") as tstf:
        mkf.write(
            "# ========================================================================\n"
        )
        mkf.write("# AUTO-GENERATED MAKEFILE -- DO NOT EDIT DIRECTLY\n")
        mkf.write("# Edit gen_makefile.py and re-run it to regenerate.\n\n")
        mkf.write(
            "# ========================================================================\n\n"
        )

        mkf.write("CC = gcc\n")
        mkf.write("CXX = g++\n")
        mkf.write("TIME_FLAGS = -DTIMING_ANALYSIS\n")
        mkf.write("COST_FLAGS = -DCOST_ANALYSIS\n")
        mkf.write("MMRY_FLAGS = -DMEMORY_ANALYSIS\n")
        mkf.write(f"SRC_DIR := {rel_src}\n\n")
        mkf.write(".PHONY: all all_release all_debug clean\n\n")

        # Top-level all target (keep it the first target in the makefile s.t. it is the default one)
        mkf.write("all: all_release\n\n")

        # Directory creation for debug builds
        mkf.write("debug:\n")
        mkf.write("\tmkdir -p $@\n\n")

        # Define build configurations
        build_types = [("release", False, "."), ("debug", True, "debug")]
        all_targets = {}  # VF: <- this variable is written but never read?
        for config_name, is_debug, build_dir in build_types:
            mkf.write(f"# Build configuration: {config_name}\n")
            if is_debug:
                # The intent with `conservative_architecture` was to be able to run in the gitlab CI.
                # Unfortunately, this doesn't seem to be conservative enough. We'd probably also have
                # to disable the AVX2 and/or BMI2
                cflags = "-g -O0 -mbmi2 -mavx2" + (
                    "" if conservative_architecture else " -march=native"
                )
                cxxflags = "-g -O0 -std=c++20"
            else:
                cflags = "-O3 -mbmi2 -mavx2" + (
                    "" if conservative_architecture else " -march=native"
                )
                cxxflags = "-O3 -std=c++20"

            # Shared C++ object files
            mkf.write(f"# Shared C++ object files for {config_name}\n")
            shared_objs = [
                ("generator.o", ["$(SRC_DIR)/generator.cpp"]),
                (
                    "correctness.o",
                    ["$(SRC_DIR)/correctness.cpp", f"{build_dir}/generator.o"],
                ),
                (
                    "measure_time.o",
                    ["$(SRC_DIR)/measure.cpp", f"{build_dir}/generator.o"],
                    " $(TIME_FLAGS)",
                ),
                (
                    "measure_cost.o",
                    ["$(SRC_DIR)/measure.cpp", f"{build_dir}/generator.o"],
                    " $(COST_FLAGS)",
                ),
                (
                    "measure_mmry.o",
                    [
                        "$(SRC_DIR)/measure.cpp",
                        f"{build_dir}/generator.o",
                        "../memory.h",
                    ],
                    " $(MMRY_FLAGS)",
                ),
            ]
            for obj, deps, *extra in shared_objs:
                dep_str = " ".join(deps)
                extra_flags = extra[0] if extra else ""
                order_only = f" | {build_dir}" if build_dir != "." else ""
                mkf.write(f"{build_dir}/{obj}: {dep_str}{order_only}\n")
                mkf.write(f"\t$(CXX) {cxxflags}{extra_flags} -c $< -o $@\n\n")

            # Solver object files
            mkf.write(f"# Solver object files for {config_name}\n")
            for impl_dir, solver, _, extension, solver_flags in solvers:
                src = os.path.join(rel_impl(impl_dir), f"solver_{solver}.{extension}")
                compiler = "$(CXX)" if extension == "cpp" else "$(CC)"
                solver_objs = [
                    (f"solver_{solver}.o", [src]),
                    (f"time_solver_{solver}.o", [src], " $(TIME_FLAGS)"),
                    (f"cost_solver_{solver}.o", [src], " $(COST_FLAGS)"),
                    (f"mmry_solver_{solver}.o", [src, "../memory.h"], " $(MMRY_FLAGS)"),
                ]
                for obj, deps, *extra in solver_objs:
                    dep_str = " ".join(deps)
                    extra_flags = extra[0] if extra else ""
                    order_only = f" | {build_dir}" if build_dir != "." else ""
                    mkf.write(f"{build_dir}/{obj}: {dep_str}{order_only}\n")
                    mkf.write(
                        f"\t{compiler} {cflags}{extra_flags} {solver_flags} -c $< -o $@\n"
                    )

            # Executables
            targets = []
            for _, solver, conv, _, _ in solvers:
                conv_src = os.path.join(rel_conv, f"conv_{conv}.cpp")
                test_path = os.path.join(rel_correctness, f"correctness_{solver}")
                tstf.write(f'echo "TESTING {solver}"\n')
                tstf.write(f"{test_path}\n")
                execs = [
                    (
                        f"correctness_{solver}",
                        [
                            f"{build_dir}/correctness.o",
                            f"{build_dir}/generator.o",
                            f"{build_dir}/solver_{solver}.o",
                            conv_src,
                        ],
                        "",
                    ),
                    (
                        f"timing_{solver}",
                        [
                            f"{build_dir}/measure_time.o",
                            f"{build_dir}/generator.o",
                            f"{build_dir}/time_solver_{solver}.o",
                            conv_src,
                        ],
                        "",
                    ),
                    (
                        f"cost_{solver}",
                        [
                            f"{build_dir}/measure_cost.o",
                            f"{build_dir}/generator.o",
                            f"{build_dir}/cost_solver_{solver}.o",
                            conv_src,
                        ],
                        " $(COST_FLAGS)",
                    ),
                    (
                        f"memory_{solver}",
                        [
                            f"{build_dir}/measure_mmry.o",
                            f"{build_dir}/generator.o",
                            f"{build_dir}/mmry_solver_{solver}.o",
                            conv_src,
                        ],
                        " $(MMRY_FLAGS)",
                    ),
                ]
                for exec_name, objs, extra_flags in execs:
                    obj_str = " ".join(objs)
                    order_only = f" | {build_dir}" if build_dir != "." else ""
                    target = (
                        f"{build_dir}/{exec_name}" if build_dir != "." else exec_name
                    )
                    targets.append(target)
                    mkf.write(f"{target}: {obj_str}{order_only}\n")
                    mkf.write(f"\t$(CXX) {cxxflags}{extra_flags} {obj_str} -o $@\n\n")

            all_targets[config_name] = targets
            mkf.write(f"all_{config_name}: {' '.join(targets)}\n\n")

        # Standalone Executables
        standalones = [
            (
                "microbenchmark",
                ["./generator.o", "../microbenchmark.cpp"],
                "-std=c++20 -O3 -mbmi2 -mavx2 -march=native",
            ),
            (
                "debug/microbenchmark",
                ["./generator.o", "../microbenchmark.cpp"],
                "-std=c++20 -O1 -g -mbmi2 -mavx2 -march=native",
            ),
        ]
        for exec_name, deps, flags in standalones:
            dep_str = " ".join(deps)
            target = f"{exec_name}"
            mkf.write(f"{target}: {dep_str}\n")
            mkf.write(f"\t$(CXX) {flags} {dep_str} -o $@\n\n")

        # Clean target
        mkf.write("clean:\n")
        mkf.write("\trm -f *.o correctness_* timing_* cost_* memory_*\n")
        mkf.write("\trm -rf debug/*\n")

    # like `chmod +x`
    file = Path(tester_path)
    file.chmod(file.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(
        f"Wrote Makefile to {makefile_path} with {len(solvers)} solvers (release in build/ and debug in build/debug/)."
    )


def main():
    solvers = find_solvers(IMPL_DIRS)
    write_makefile(
        solvers,
        CONV_DIR,
        SRC_DIR,
        MAKEFILE_PATH,
        TESTER_PATH,
        len(sys.argv) > 1 and sys.argv[1] == "CI",
    )


if __name__ == "__main__":
    main()
