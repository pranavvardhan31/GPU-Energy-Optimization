#!/bin/bash
#SBATCH --job-name=LAPT_Hi
#SBATCH --partition=gpu_l40 
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --output=/home/bt2/22CS10019/lowres-cve/lapt_hi_logs_%j.txt

source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy_env

# Fixed path: pointing to scripts/ instead of src/
sed -i 's/\r$//' /home/bt2/22CS10019/lowres-cve/lapt/scripts/llama3hi.sh
bash /home/bt2/22CS10019/lowres-cve/lapt/scripts/llama3hi.sh