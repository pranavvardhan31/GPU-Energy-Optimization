#!/bin/bash

# Force the node to stand in the correct folder
cd /home/bt2/22CS10019/lowres-cve/lapt/src

#####
# Absolute Paths & Parameters
#####
model_base_dir="/home/bt2/22CS10019/lowres-cve/models"
lapt_data_dir="/home/bt2/22CS10019/lowres-cve/data"

lang_codes=(
    "hi"
    "te"
)

# Training 'align' and 'mean'
methods=(
    "align"
    "mean"
)

for lang_code in "${lang_codes[@]}"; do
    for method in "${methods[@]}"; do
        
        echo "=== Starting LAPT for ${lang_code} using ${method} method ==="

        python main_2x2ls.py \
            --dataset_path ${lapt_data_dir}/cc100_${lang_code}_30K_llama3 \
            --output_dir ${model_base_dir}/Meta-Llama-3-3B-${lang_code}-30K-${method}-tuned/ \
            --model_name_or_path ${model_base_dir}/Meta-Llama-3-3B-${lang_code}-30K-${method} \
            --tokenizer_name_or_path ${model_base_dir}/Meta-Llama-3-3B-${lang_code}-30K-${method} \
            --model_type llama3 \
            --seed 42 \
            --eval_strategy no \
            --logging_steps 5 \
            --learning_rate 1e-4 \
            --weight_decay 0.01 \
            --warmup_steps 100 \
            --num_train_epochs 2 \
            --per_device_train_batch_size 4 \
            --gradient_accumulation_steps 2 \
            --prediction_loss_only \
            --do_train \
            --lr_scheduler_type cosine \
            --disable_tqdm True \
            --label_names labels \
            --remove_unused_columns False \
            --save_strategy epoch \
            --bf16 \
            --gradient_checkpointing True \
            --tune_embeddings \
            --copy_lm_head

        echo "=== Completed LAPT for ${lang_code} using ${method} ==="
    done
done