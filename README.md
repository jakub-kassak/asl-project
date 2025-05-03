# ASL Prime Implicants for Quine-McCluskey

In this project we optimize the procedure of reducing the minterms (The set of all configurations that should result in a 1 output) into the prime implicants.
(The set of all **partial** configurations that are implied by the minterms and can't be reduced more).

## Compiling the Project

Run `./gen_makefile.py`. Then navigate to the `build/` directory and there, run `make all` (or `make -j all`) (or just build a specific target; see below).

We have several implementations of the solver, and for each one of these, we have several compilation targets:

- `correctness` for testing the correctness of the implementation
- `timing` for measuring the runtime of the implementation
- `cost` for measuring the op count of the implementation

In the generated makefile, there are targets of the form `${target_kind}_${solver_name}`. For example, `correctness_u64_lattice`. Each of these produces one executable, which also has that name.

We have a `nix-shell` that sets the environment up to compile the project. Then we can use the `Makefile` to compile the project for us. (VF: this isn't necessary for the compilation, but might be useful if you know what it does)

For example, `make cost_u64` (in the `build/` directory OR add `-c build` to forgo changing directory) compiles a binary `cost_u64`. Running `make` without specifying will compile all available binaries.

## Using the binary

The tl;dr is that you run the binaries built by the makefile in `build/` or `build/debug` (compiled with -g -O0 flags). Some of them take command-line arguments. They tell you when you provide the arguments incorrectly.

## Benchmarks

### Cost Analysis

We can count algorithm operations for any execution by including `cost.h` and then where applicable add `ALGO_OP(count)`.

The `cost_<solver_name>` targets produce binaries that do the cost counting. One can execute them with:

```
./cost_<solver_name> [-s <seed> | -d <density> | -v] <n>
```

The binary will print out `ALGO_OP` in the first line and `SUPPORT_OP` in the second (use `-v` to print out complete information).

If we also want to count the operations we perform around the algorithm to make it executable we can add `SUPPORT_OP(count)`.

### Timing (Cycles and Nanoseconds)

We can time how long (in both cycles and seconds) of any implementations via the binary `timing_<solver_name>`. In particular, you can run

```
./timing_<solver_name> [-s <seed> | -d <density> | -v] <n>
```

to get both aforementioned values. In particular, the number of cycles and duration are returned in the first and second line respectively (use `-v` to print out complete information).

### Memory Analysis (Creates a trace file of memory accesses)

We can create memory traces of any implementation that has it added via the binary `memory_<solver_name>`. In particular, you can run

```
./memory_<solver_name> [-s <seed> | -d <density> | -v] <n>
```

To add memory tracing to an array the workflow looks as follow:
```c
MEMORY_START("numbers", 32); // Creates the trace file as root out/numbers.trace
int numbers[32] = {1};

for(size_t i = 0; i < 31; i++) {
    MEMORY_MARKER("i"); // Adds a marker line we can use in analysis
    MEMORY_ACCESS(i); // Tracks the access on the location i.
    MEMORY_ACCESS(i+1);
    numbers[i+1] = numbers[i] + 1;
}

MEMORY_DONE("numbers"); // Closes the file 
```

## Plotting

To generate a plot, run the following commands (after you have generated the corresponding implementation binaries):

```
python3 plotter.py [-n <max_n>] <runtime/performance/roofline> <impl_names...>"
```

This will generate a PNG image in `out` as `<plot_type>_plot_<curr_time>.png`.

NOTE: Currently we default to `n=16`.
