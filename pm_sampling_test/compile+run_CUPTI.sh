#!/bin/bash
/usr/local/cuda-12.8/bin/nvcc -O3 -DMAT_N=500 -DTILE=32 snippet.cu \
  -I/usr/local/cuda-12.8/targets/x86_64-linux/include \
  -I./common \
  -L/usr/local/cuda-12.8/targets/x86_64-linux/lib \
  -lcupti -lcuda -o snippet

# -i sets interval (2 microseconds here)
# -m sets PC metrics to use
# e.g., ./pm_sampling_gemm -i 2000 -m sm__inst_executed.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed

./snippet -i 2000
