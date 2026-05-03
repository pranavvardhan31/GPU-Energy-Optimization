#!/bin/bash

# Navigate to the actual source folder
cd /home/bt2/22CS10019/lowres-cve/initialization/src

# INJECT TOKEN HERE: To bypass the 403 error when downloading the base model
export HF_TOKEN="" #<-----insert your api token

#####
# Parameters (Wired for Cluster 3)
#####
tokenizer_base_dir="/home/bt2/22CS10019/lowres-cve/tokenizers"
model_base_dir="/home/bt2/22CS10019/lowres-cve/models"
cc_100_extracted_file_dir="/home/bt2/22CS10019/lowres-cve/data"
cache_dir="/home/bt2/22CS10019/.cache/huggingface/hub"

# Create the output models directory
mkdir -p ${model_base_dir}

lang_codes=(
    "hi"
    "te"
)

# The paper tests 3 ways of initializing the new tokens to see which is best
methods=(
    "align"
    "mean"
)

for lang_code in "${lang_codes[@]}"; do
    for method in "${methods[@]}"; do
        
        echo "=== Initializing ${lang_code} with method: ${method} ==="
        
        # align
        if [ "$method" == "align" ]; then
            python main.py \
                --source_model_name_or_path meta-llama/Llama-3.2-3B-Instruct \
                --target_tokenizer_name_or_path ${tokenizer_base_dir}/Meta-Llama-3-3B-${lang_code}-30K/ \
                --output_dir ${model_base_dir}/Meta-Llama-3-3B-${lang_code}-30K-align \
                --cache_dir ${cache_dir} \
                --method align \
                --dataset_path ${cc_100_extracted_file_dir}/${lang_code}_30K.txt \
                --proj
        
        # mean, baseline
        elif [ "$method" == "mean" ] || [ "$method" == "baseline" ]; then
            
            python main.py \
                --source_model_name_or_path meta-llama/Llama-3.2-3B-Instruct \
                --target_tokenizer_name_or_path ${tokenizer_base_dir}/Meta-Llama-3-3B-${lang_code}-30K/ \
                --output_dir ${model_base_dir}/Meta-Llama-3-3B-${lang_code}-30K-${method} \
                --cache_dir ${cache_dir} \
                --method ${method} \
                --proj

        else
            echo "Invalid method: ${method}"
        fi
    done
done

echo "=== Initialization 100% Complete! ==="