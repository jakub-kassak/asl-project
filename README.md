# ASL Prime Implicants for Quine-McCluskey

In this project we optimize the procedure of reducing the minterms (The set of all configurations that should result in a 1 output) into the prime implicants.
(The set of all **partial** configurations that are implied by the minterms and can't be reduced more).

## Compiling the Project

Run `./gen_makefile.py`. Then navigate to the `build/` directory and there, run `make all` (or `make -j all`) (or just build a specific target; see below).

We have several implementations of the solver, and for each one of these, we have several compilation targets:

* `correctness` for testing the correctness of the implementation
* `timing` for measuring the runtime of the implementation
* `cost` for measuring the op count of the implementation

In the generated makefile, there are targets of the form `${target_kind}_${solver_name}`. For example, `correctness_u64_lattice`. Each of these produces one executable, which also has that name.

We have a `nix-shell` that sets the environment up to compile the project. Then we can use the `Makefile` to compile the project for us. (VF: this isn't necessary for the compilation, but might be useful if you know what it does)

## Using the binary

The tl;dr is that you run the binaries built by the makefile in `build/`. Some of them take command-line arguments. They tell you when you provide the arguments incorrectly.

## Benchmarks

### Cost Analysis

We can count algorithm operations for any execution by including `cost.h` and then where applicable add `ALGO_OP(count)`.
Using `compile_cost.sh <name>` we can then compile a binary that does cost counting and execute it with `./cost_<name> <n> <seed> [density]`.
If we also want to count the operations we perform around the algorithm to make it executable we can add `SUPPORT_OP(count)`.

For example, `./compile_cost.sh u64` would generate a binary `cost_u64` in the root directory of the repository.

## Testing

