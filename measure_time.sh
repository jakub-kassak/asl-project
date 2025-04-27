outfile="measurements.csv"

echo "impl,n,seed,time" > $outfile

seed=0

for i in {0..30}
do
  for n in {3..13}
  do
    echo -n "bool strings,$n,$seed," >> $outfile
    ./timing_bool_str $n $seed >> $outfile
    echo -n "u64,$n,$seed," >> $outfile
    ./timing_u64 $n $seed >> $outfile
    echo -n "u32,$n,$seed," >> $outfile
    ./timing_u32 $n $seed >> $outfile
  done
done
