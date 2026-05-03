import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from tqdm import tqdm
from codecarbon import EmissionsTracker
from zeus.monitor import ZeusMonitor
import os

# Load the Model and hte Dataset
MODEL_NAME = "Qwen/Qwen3.5-9B"
INPUT_FILE = "QA/dolly_te.csv"

################################################################################################################
################################################################################################################

if MODEL_NAME == "Qwen/Qwen3.5-9B":
    OUTPUT_FILE     = "outputs/Qwen3.5-9B/results_te.csv"
    LOG_DIR         = "logs/Qwen3.5-9B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Telugu"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    ]
    terminators = [t for t in terminators if t is not None]

    model.eval()
    print("Model loaded.")

    df = pd.read_csv(INPUT_FILE)
    df = df.head(1000)
    df["context"] = df["context"].fillna("").astype(str)

    results = []

    monitor = ZeusMonitor(gpu_indices=[0])

    tracker = EmissionsTracker(
        project_name="dolly_te",
        output_dir=LOG_DIR,
        output_file="emissions_te.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_te") #Zeus start

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[TELUGU] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "మీరు ఒక సహాయకరమైన ప్రశ్న-జవాబు సహాయకుడు. "
                    "కేవలం తెలుగు భాషలో మాత్రమే సమాధానం ఇవ్వండి. "
                    "వేరే భాషలు ఉపయోగించవద్దు. "
                )
            },
            {
                "role": "user",
                "content": (
                    f"సూచన: {row['instruction']}\n"
                    f"సందర్భం: {row['context']}\n"
                    "ప్రశ్నకు కేవలం తెలుగులో మాత్రమే సమాధానం ఇవ్వండి."
                )
            }
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_LEN,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,             
                temperature=0.2,            
                top_p=0.9,
                repetition_penalty=1.05,    
                eos_token_id=terminators,   
                pad_token_id=tokenizer.pad_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()

        results.append({
            "language":      LANGUAGE,
            "instruction":   row["instruction"],
            "model_output":  response,
            "input_words":   len(text.split()),
            "output_words":  len(response.split()),
            "input_tokens":  len(tokenizer.encode(text)),
            "output_tokens": len(tokenizer.encode(response)),
        })

    zeus_stats = monitor.end_window("inference_te")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")
    
    print(f"[TELUGU] Zeus Energy: {zeus_stats.total_energy} Joules")
    
    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_te.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[TELUGU] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[TELUGU] Results saved → {OUTPUT_FILE}")

################################################################################################################
################################################################################################################

if MODEL_NAME == "Qwen/Qwen3-8B":
    OUTPUT_FILE     = "outputs/Qwen3-8B/results_te.csv"
    # OUTPUT_FILE     = "outputs/Qwen3-8B/test_te.csv"
    LOG_DIR         = "logs/Qwen3-8B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Telugu"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    ]
    terminators = [t for t in terminators if t is not None]

    model.eval()
    print("Model loaded.")

    df = pd.read_csv(INPUT_FILE)
    df = df.head(1000)
    df["context"] = df["context"].fillna("").astype(str)

    results = []

    monitor = ZeusMonitor(gpu_indices=[0])

    tracker = EmissionsTracker(
        project_name="dolly_te",
        output_dir=LOG_DIR,
        output_file="emissions_te.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_te")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[TELUGU] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "మీరు ఒక సహాయకరమైన ప్రశ్న-జవాబు సహాయకుడు. "
                    "కేవలం తెలుగు భాషలో మాత్రమే సమాధానం ఇవ్వండి. "
                    "వేరే భాషలు ఉపయోగించవద్దు. "
                )
            },
            {
                "role": "user",
                "content": (
                    f"సూచన: {row['instruction']}\n"
                    f"సందర్భం: {row['context']}\n"
                    "ప్రశ్నకు కేవలం తెలుగులో మాత్రమే సమాధానం ఇవ్వండి."
                )
            }
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_LEN,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,             
                temperature=0.2,            
                top_p=0.9,
                repetition_penalty=1.05,    
                eos_token_id=terminators,   
                pad_token_id=tokenizer.pad_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()

        results.append({
            "language":      LANGUAGE,
            "instruction":   row["instruction"],
            "model_output":  response,
            "input_words":   len(text.split()),
            "output_words":  len(response.split()),
            "input_tokens":  len(tokenizer.encode(text)),
            "output_tokens": len(tokenizer.encode(response)),
        })

    zeus_stats = monitor.end_window("inference_te")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")
    
    print(f"[TELUGU] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_te.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[TELUGU] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[TELUGU] Results saved → {OUTPUT_FILE}")

################################################################################################################
################################################################################################################

if MODEL_NAME == "meta-llama/Llama-3.2-3B-Instruct":
    OUTPUT_FILE     = "outputs/Llama-3.2-3B/results_te.csv"
    # OUTPUT_FILE     = "outputs/Llama-3.2-3B/test_te.csv"
    LOG_DIR         = "logs/Llama-3.2-3B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Telugu"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Llama 3 specifically uses <|eot_id|> to end conversations
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    terminators = [t for t in terminators if t is not None]

    model.eval()
    print("Model loaded.")

    df = pd.read_csv(INPUT_FILE)
    df = df.head(1000)
    df["context"] = df["context"].fillna("").astype(str)

    results = []

    monitor = ZeusMonitor(gpu_indices=[0])

    tracker = EmissionsTracker(
        project_name="dolly_te",
        output_dir=LOG_DIR,
        output_file="emissions_te.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_te")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[TELUGU] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "మీరు ఒక సహాయకరమైన ప్రశ్న-జవాబు సహాయకుడు. "
                    "కేవలం తెలుగు భాషలో మాత్రమే సమాధానం ఇవ్వండి. "
                    "వేరే భాషలు ఉపయోగించవద్దు. "
                )
            },
            {
                "role": "user",
                "content": (
                    f"సూచన: {row['instruction']}\n"
                    f"సందర్భం: {row['context']}\n"
                    "ప్రశ్నకు కేవలం తెలుగులో మాత్రమే సమాధానం ఇవ్వండి."
                )
            }
        ]
        # Removed enable_thinking=False as it is Qwen-specific
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_LEN,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,             
                temperature=0.2,            
                top_p=0.9,
                repetition_penalty=1.05,    
                eos_token_id=terminators,   
                pad_token_id=tokenizer.pad_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()

        results.append({
            "language":      LANGUAGE,
            "instruction":   row["instruction"],
            "model_output":  response,
            "input_words":   len(text.split()),
            "output_words":  len(response.split()),
            "input_tokens":  len(tokenizer.encode(text)),
            "output_tokens": len(tokenizer.encode(response)),
        })

    zeus_stats = monitor.end_window("inference_te")
    emissions = tracker.stop()
    
    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")
    
    print(f"[TELUGU] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_te.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[TELUGU] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[TELUGU] Results saved → {OUTPUT_FILE}")