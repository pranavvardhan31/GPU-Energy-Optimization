#!/bin/bash
cd /home/bt2/22CS10019/lowres-cve/lapt/src

export PYTORCH_ALLOC_CONF="expandable_segments:True"

model_base_dir="/home/bt2/22CS10019/lowres-cve/models"
lapt_data_dir="/home/bt2/22CS10019/lowres-cve/data"
lang_code="hi"
methods=("align" "mean")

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
        --learning_rate 1e-5 \
        --weight_decay 0.01 \
        --warmup_ratio 0.05 \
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
        --copy_lm_head \
        --save_total_limit 1 \
        --optim paged_adamw_8bit \
        --use_liger_kernel True
    echo "=== Completed LAPT for ${lang_code} using ${method} ==="
done