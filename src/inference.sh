#!/bin/bash

application="ML"
input_size_gb=150
mpi_processes=16
openmp_threads=4
cpu_cores=64

echo "Inferencing for  \
application=${application}, \
input_size_gb=${input_size_gb}, \
mpi_processes=${mpi_processes}, \
openmp_threads=${openmp_threads}, \
cpu_cores=${cpu_cores},"

predicted_mem=$(python3 predict.py ${application} ${input_size_gb} ${mpi_processes} ${openmp_threads} ${cpu_cores})
echo "predicted_memory is ${predicted_mem}"
echo "Inference Completed"