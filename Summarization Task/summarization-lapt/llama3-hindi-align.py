import torch
import os
import pandas as pd
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from codecarbon import EmissionsTracker
from zeus.monitor import ZeusMonitor
import evaluate
from tqdm import tqdm
from tabulate import tabulate

def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_csv_path = os.path.join(output_dir, "hindi_align_results.csv")

    print("Initializing Energy Trackers...")
    tracker = EmissionsTracker(
        project_name="llama3.2_3b_instruct_hindi_summarization",
        output_dir=output_dir,
        output_file="emissions_hindi_align.csv",
        log_level="error"
    )
    tracker.start()

    zeus_monitor = ZeusMonitor(gpu_indices=[0]) 
    zeus_monitor.begin_window("stage1_base_align")

    print("Loading Base Model and Tokenizer...")
    # NOTE: Change this to your local LAPT model path when evaluating the tuned model!
    model_id = "/home/bt2/22CS10019/lowres-cve/models/Meta-Llama-3-3B-hi-30K-align-tuned" 
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16
        # attn_implementation="flash_attention_2" # Highly recommended for speed
    )

    print("Loading Dataset and Evaluation Metrics...")
    # dataset = load_dataset("csebuetnlp/xlsum", "hindi", split="train[:500]")
    dataset = load_dataset("csv", data_files="../xlsum/xlsum_hindi_500.csv")["train"]    

    # Load all three metrics
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")
    bertscore = evaluate.load("bertscore")

    results_data = []
    predictions = []
    references = []
    
    input_tokens_list = []
    output_tokens_list = []
    output_words_list = []

    # Define the stop tokens for the Instruct model
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    print("Starting Inference Loop...")
    for item in tqdm(dataset):
        article = item['text']
        reference_summary = item['summary']
        references.append(reference_summary)

        # 1. Setup the chat format (UPDATED PROMPT FOR STRICT LENGTH)
        messages = [
            {
                "role": "system", 
                "content": "You are an expert summarizer. Provide a highly concise, crisp summary of the article in exactly 2 to 3 sentences in Hindi. Do not include introductory filler."
            },
            {
                "role": "user", 
                "content": article
            }
        ]

        # 2. Apply chat template as a string
        prompt_string = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # 3. Tokenize perfectly to get both input_ids and attention_mask
        inputs = tokenizer(prompt_string, return_tensors="pt", truncation=True, max_length=4000).to(model.device)

        # 4. Generate the summary (Reduced max_new_tokens slightly since we only want 3 sentences)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256, 
                temperature=0.3,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=terminators
            )

        # 5. Token calculations for this step
        input_len = inputs['input_ids'].shape[1]
        generated_tokens = outputs[0][input_len:]
        output_len = len(generated_tokens)

        generated_summary = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        # Using the standard strip now since EOS/EOT handles the stopping
        generated_summary = generated_summary.strip()
        
        # Track lengths
        input_tokens_list.append(input_len)
        output_tokens_list.append(output_len)
        output_words_list.append(len(generated_summary.split()))

        predictions.append(generated_summary)

        results_data.append({
            "Article": article,
            "Reference_Summary": reference_summary,
            "Generated_Summary": generated_summary
        })

    print("Inference complete. Stopping trackers...")
    energy_measurement = zeus_monitor.end_window("stage1_base_align")
    emissions = tracker.stop()

    print(f"Saving generated summaries to {output_csv_path}...")
    df = pd.DataFrame(results_data)
    df.to_csv(output_csv_path, index=False, encoding='utf-8')

    total_in_tokens = sum(input_tokens_list)
    total_out_tokens = sum(output_tokens_list)
    op_per_ip_ratio = total_out_tokens / total_in_tokens if total_in_tokens > 0 else 0

    op_tokens_per_word_list = [
        out_tok / max(words, 1) 
        for out_tok, words in zip(output_tokens_list, output_words_list)
    ]
    median_op_per_word = np.median(op_tokens_per_word_list) if op_tokens_per_word_list else 0

    zeus_data = {
        "model": [model_id],
        "language": ["Hindi"],
        "total_energy_joules": [energy_measurement.total_energy],
        "time_seconds": [energy_measurement.time]
    }
    zeus_df = pd.DataFrame(zeus_data)
    zeus_df.to_csv(os.path.join(output_dir, "zeus_hindi_align.csv"), index=False)

    print("Computing NLP Scores...")
    
    # Compute ROUGE
    rouge_results = rouge.compute(predictions=predictions, references=references)
    
    # Compute METEOR
    meteor_results = meteor.compute(predictions=predictions, references=references)
    
    # Compute BERTScore (Must specify multilingual model for Hindi)
    print("Calculating BERTScore...")
    bertscore_results = bertscore.compute(
        predictions=predictions, 
        references=references, 
        lang="hi",
        model_type="bert-base-multilingual-cased"
    )
    avg_bert_f1 = sum(bertscore_results['f1']) / len(bertscore_results['f1'])

    cc_df = pd.read_csv(os.path.join(output_dir, "emissions_hindi_align.csv"))
    latest_run = cc_df.iloc[-1]

    print("\n" + "="*50)
    print("EVALUATION RESULTS FOR LAPT MODEL (ALIGN)")
    print("="*50)

    rouge_table = [
        ["ROUGE-1", f"{rouge_results['rouge1']:.4f}"],
        ["ROUGE-2", f"{rouge_results['rouge2']:.4f}"],
        ["ROUGE-L (Sentence)", f"{rouge_results['rougeL']:.4f}"],
        ["METEOR", f"{meteor_results['meteor']:.4f}"],
        ["BERTScore (F1)", f"{avg_bert_f1:.4f}"]
    ]
    print("\n[ NLP METRICS ]")
    print(tabulate(rouge_table, headers=["Metric", "Score"], tablefmt="github"))

    token_metrics = [
        ["Total Input Tokens", total_in_tokens],
        ["Total Output Tokens", total_out_tokens],
        ["O/P Tokens per Input Token", f"{op_per_ip_ratio:.4f}"],
        ["Median O/P Tokens per Word", f"{median_op_per_word:.4f}"]
    ]
    print("\n[ TOKEN METRICS ]")
    print(tabulate(token_metrics, headers=["Metric", "Value"], tablefmt="github"))

    energy_metrics = [
        ["Total Duration (s)", f"{latest_run['duration']:.4f}"],
        ["Zeus Total Energy (Joules)", f"{energy_measurement.total_energy:.4f}"],
        ["CodeCarbon Energy Consumed (kWh)", f"{latest_run['energy_consumed']:.6f}"],
        ["CodeCarbon GPU Energy (kWh)", f"{latest_run['gpu_energy']:.6f}"],
        ["Total Emissions (kg CO2)", f"{latest_run['emissions']:.6f}"],
        ["Avg CPU Power (W)", f"{latest_run.get('cpu_power', 'N/A')}"],
        ["Avg GPU Power (W)", f"{latest_run.get('gpu_power', 'N/A')}"],
        ["Avg CPU Utilization (%)", f"{latest_run.get('cpu_utilization_percent', 'N/A')}"],
        ["Avg GPU Utilization (%)", f"{latest_run.get('gpu_utilization_percent', 'N/A')}"]
    ]
    print("\n[ HARDWARE & ENERGY METRICS ]")
    print(tabulate(energy_metrics, headers=["Metric", "Value"], tablefmt="github"))
    print("="*50 + "\n")

if __name__ == "__main__":
    main()