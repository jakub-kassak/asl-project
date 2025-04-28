outfile="measurements.csv"

echo "impl,n,seed,time" > $outfile

seed=0

for i in {0..30}
do
  for n in {4..15}
  do
    #echo -n "enum array,$n,$seed," >> $outfile
    #./timing_enum_arr $n $seed >> $outfile
    echo -n "u64,$n,$seed," >> $outfile
    ./timing_u64 $n $seed >> $outfile
    #echo -n "u64 no rec,$n,$seed," >> $outfile
    #./timing_u64_no_rec $n $seed >> $outfile
    echo -n "u64 no recheck,$n,$seed," >> $outfile
    ./timing_u64_no_recheck $n $seed >> $outfile
    echo -n "u64 no recheck + bit count,$n,$seed," >> $outfile
    ./timing_u64_bit_count $n $seed >> $outfile
    echo -n "u64 lattice,$n,$seed," >> $outfile
    ./timing_u64_lattice $n $seed >> $outfile
    #echo -n "u32,$n,$seed," >> $outfile
    #./timing_u32 $n $seed >> $outfile
  done
done
