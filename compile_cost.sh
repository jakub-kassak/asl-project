set -o xtrace
gcc -O3 -DCOST_ANALYSIS implementations/solver_$1.c -c -o build/cost_solver_$1.o
g++ -DCOST_ANALYSIS timing.cpp generator.cpp implementations/conv_$1.cpp build/cost_solver_$1.o -std=c++20 -o cost_$1
