#!/bin/bash
#SBATCH --job-name=LAPT_Train
#SBATCH --partition=gpu_l40           
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --output=/home/bt2/22CS10019/lowres-cve/lapt_logs_%j.txt  

source ~/miniconda3/etc/profile.d/conda.sh
conda activate energy_env

sed -i 's/\r$//' /home/bt2/22CS10019/lowres-cve/lapt/scripts/llama3.sh

bash /home/bt2/22CS10019/lowres-cve/lapt/scripts/llama3.sh