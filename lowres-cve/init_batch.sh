#!/bin/bash
#SBATCH --job-name=Llama_Init
#SBATCH --partition=gpu_l40           
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --output=/home/bt2/22CS10019/lowres-cve/init_logs_%j.txt  

# 1. Force the node to stand in the correct folder
cd /home/bt2/22CS10019/lowres-cve

# 2. Boot up the environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy_env

echo "=== Starting Llama 3B Vocabulary Initialization ==="

# 3. Fire the inner script
bash /home/bt2/22CS10019/lowres-cve/initialization/scripts/llama3.sh

echo "=== Initialization Batch Complete! ==="