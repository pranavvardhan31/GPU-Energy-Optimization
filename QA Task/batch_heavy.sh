#!/bin/bash
#SBATCH --job-name=LAPT_Heavy
#SBATCH --partition=gpu_l40           
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --mem=48G
#SBATCH --output=/home/bt2/22CS10019/gpu_energy_project/heavy_logs_%j.txt  

# 1. Force the node to stand in the correct folder
cd /home/bt2/22CS10019/gpu_energy_project

# 2. Boot up the environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy_env

# 3. VIP Access
export HF_TOKEN="" #<-----insert your api token

echo "=== Starting Hindi Llama 3B Align Runs ==="
python hindi_align_tuned.py

echo "=== Starting Hindi Llama 3B Mean Runs ==="
python hindi_mean_tuned.py

echo "=== Inference Completed! ==="