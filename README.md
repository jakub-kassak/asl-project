# ASL Prime Implicants for Quine-McCluskey
In this project we optimize the procedure of reducing the minterms (The set of all configurations that should result in a 1 output) into the prime implicants.
 (The set of all **partial** configurations that are implied by the minterms and can't be reduced more).

 ## Compiling the Project
We have a `nix-shell` that sets the environment up to compile the project. Then we can use the `Makefile` to compile the project for us.

- `make main` to create the executable as `build/main`.
- `make build/main_[DIM]` to create the executable as `build/main_[DIM]` which is optimized for the given variable count (DIM).
- `make run arg=[arg]` runs the executable in `build/main arg`
- `make run-debug arg=[arg]` runs the executable in `build/debug/main arg` which gets compiled with the `-DDEBUG` flag to allow debugging.


## Using the binary
With `build/main [input file]` we can run the binary on some input file. This can also be achieved by runnint `make run arg=[input file]`.

## Benchmarks
TODO

## Testing
TODO