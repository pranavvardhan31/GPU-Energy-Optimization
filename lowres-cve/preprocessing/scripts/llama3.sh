#!/bin/bash

cd /home/bt2/22CS10019/lowres-cve/preprocessing/src

export HF_TOKEN="" #<-----insert your api token

#####
# Parameters
#####
# Fixed paths for Cluster 3
tokenizer_base_dir="/home/bt2/22CS10019/lowres-cve/tokenizers"
lapt_data_dir="/home/bt2/22CS10019/lowres-cve/data"

vocab_size=50000
num_sentences=30000

lang_codes=(
    "hi"
    "te"
)

# Ensure tokenizer output directory exists
mkdir -p ${tokenizer_base_dir}

for lang_code in "${lang_codes[@]}"; do
    echo "=== Processing Language: ${lang_code} ==="
    
    #####
    # 1. Set up
    #####
    tokenizer_dir=${tokenizer_base_dir}/Meta-Llama-3-3B-${lang_code}-30K/
    mkdir -p $tokenizer_dir
    
    # These now point exactly to the files you downloaded
    cc100_extracted_file_path="${lapt_data_dir}/${lang_code}_30K.txt"
    ppl_extracted_file_path="${lapt_data_dir}/${lang_code}_ppl_data.txt"

    #####
    # 2. Train tokenizer
    #####
    python train_tokenizer_llama3.py \
        --corpus_path ${cc100_extracted_file_path} \
        --vocab_size ${vocab_size} \
        --output_dir ${tokenizer_dir} \
        --lang_code ${lang_code} \
        --num_new_tokens 100

    #####
    # 3. Generate training and evaluation data
    #####
    python generate_lapt_data.py \
        --data_path ${cc100_extracted_file_path} \
        --output_data_path "${lapt_data_dir}/cc100_${lang_code}_30K_llama3" \
        --tokenizer_name_or_path ${tokenizer_dir} \
        --num_workers 4 \
        --max_length 512

    python generate_lapt_data.py \
        --data_path ${ppl_extracted_file_path} \
        --output_data_path "${lapt_data_dir}/ppl_${lang_code}_30K_llama3" \
        --tokenizer_name_or_path ${tokenizer_dir} \
        --num_workers 4 \
        --max_length 2048

done

echo "=== Preprocessing Complete ==="