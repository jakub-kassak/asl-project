#/bin/bash

export N=24
g++ -std=c++20 -O3 -mbmi2 -mavx2 -march=native generator.hpp generator.cpp microbenchmark.cpp -o build/microbenchmark
g++ -std=c++20 -O3 -mbmi2 -mavx2 -march=native generator.hpp generator.cpp microbenchmark.cpp -DCOST_ANALYSIS -o build/microbenchmark_cost
build/microbenchmark -a -s 1 $N 7 impl > out/microbenchmark_output.txt
build/microbenchmark_cost -a -s 1 $N 7 impl > out/microbenchmark_cost_output.txt
build/microbenchmark -a -s 1 $N 7 max >> out/microbenchmark_output.txt
build/microbenchmark_cost -a -s 1 $N 7 max >> out/microbenchmark_cost_output.txt
python transform_micro_to_json.py
python plotter.py --lt out/microbenchmark_timings.json --lo  out/microbenchmark_operations.json -t performance
python plotter.py --lt out/microbenchmark_timings.json --lo  out/microbenchmark_operations.json -t roofline -N $N