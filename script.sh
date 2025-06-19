#/bin/bash

export N=16
export REP=1000
export REP2=200
g++ -std=c++20 -O3 -mbmi2 -mavx2 -march=native generator.hpp generator.cpp microbenchmark.cpp -o build/microbenchmark
g++ -std=c++20 -O3 -mbmi2 -mavx2 -march=native generator.hpp generator.cpp microbenchmark.cpp -DCOST_ANALYSIS -o build/microbenchmark_cost
echo "Running microbenchmark with N=$N and REP=$REP"
build/microbenchmark -r $REP -a -s 1 $N 7 impl > out/microbenchmark_output.txt
echo "impl run done"
build/microbenchmark_cost -r $REP -a -s 1 $N 7 impl > out/microbenchmark_cost_output.txt
echo "impl run cost done"
build/microbenchmark -r $REP2 -a -s 1 $N 7 max >> out/microbenchmark_output.txt
echo "max run done"
build/microbenchmark_cost -r $REP2 -a -s 1 $N 7 max >> out/microbenchmark_cost_output.txt
echo "max run cost done"
python transform_micro_to_json.py
python plotter.py --lt out/microbenchmark_timings.json --lo  out/microbenchmark_operations.json -t performance
# python plotter.py --lt out/microbenchmark_timings.json --lo  out/microbenchmark_operations.json -t roofline -N $N