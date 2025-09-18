#!/bin/bash
# Script to activate conda environment and run comparison

source /home/ay8757/miniconda3/etc/profile.d/conda.sh
conda activate myenv
cd /home/ay8757/Documents/CSE395T
python compare_normal_vs_qat.py
