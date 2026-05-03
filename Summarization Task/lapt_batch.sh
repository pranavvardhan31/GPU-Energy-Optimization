#!/bin/bash
#SBATCH --job-name=LAPT_Heavy
#SBATCH --partition=gpu_l40           
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --mem=48G
#SBATCH --output=/home/bt2/22CS10019/summarization-btp/baseline_logs_%j.txt  

# 1. Force the node to stand in the correct folder
cd /home/bt2/22CS10019/summarization-btp/summarization-lapt

# 2. Boot up the environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy_env

export HF_TOKEN="" #<-----insert your api token

echo "=== Starting Hindi Llama 3B (Align) Inference ==="
python llama3-hindi-align.py

echo "=== Starting Hindi Llama 3B (Mean) Inference ==="
python llama3-hindi-mean.py

echo "=== Inference Completed! ==="
