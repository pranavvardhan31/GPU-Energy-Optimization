import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from tqdm import tqdm
from codecarbon import EmissionsTracker
from zeus.monitor import ZeusMonitor
import os

# Load the Model and hte Dataset
MODEL_NAME = "/home/bt2/22CS10019/lowres-cve/models/Meta-Llama-3-3B-hi-30K-align-tuned"
INPUT_FILE = "QA/dolly_hi.csv"

################################################################################################################
################################################################################################################

if MODEL_NAME == "Qwen/Qwen3.5-9B":
    OUTPUT_FILE     = "outputs/Qwen3.5-9B/results_hi.csv"
    LOG_DIR         = "logs/Qwen3.5-9B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Hindi"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Define Qwen stop tokens to prevent infinite hallucination loops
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
        project_name="dolly_hi",
        output_dir=LOG_DIR,
        output_file="emissions_hi.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_hi") #Zeus start

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[HINDI] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "आप एक सहायक प्रश्न-उत्तर सहायक हैं। "
                    "केवल हिंदी भाषा में उत्तर दें। "
                    "किसी अन्य भाषा का उपयोग न करें। "
                )
            },
            {
                "role": "user",
                "content": (
                    f"निर्देश: {row['instruction']}\n"
                    f"संदर्भ: {row['context']}\n"
                    "प्रश्न का उत्तर केवल हिंदी में दें।"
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
                do_sample=True,             # Turn on sampling
                temperature=0.2,            # Low temp to stay grounded
                top_p=0.9,
                repetition_penalty=1.05,    # Gentle penalty for Indic languages
                eos_token_id=terminators,   # Tell model exactly when to stop
                pad_token_id=tokenizer.pad_token_id,
            )

        # Slice cleanly since batch size is 1
        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()

        results.append({
            "language":      LANGUAGE,
            "instruction":   row["instruction"], # Kept so you can verify output
            "model_output":  response,           # Kept so you can verify output
            "input_words":   len(text.split()),
            "output_words":  len(response.split()),
            "input_tokens":  len(tokenizer.encode(text)),
            "output_tokens": len(tokenizer.encode(response)),
        })

    zeus_stats = monitor.end_window("inference_hi")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")

    print(f"[HINDI] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_hi.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[HINDI] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[HINDI] Results saved → {OUTPUT_FILE}")

################################################################################################################
################################################################################################################

if MODEL_NAME == "Qwen/Qwen3-8B":
    OUTPUT_FILE     = "outputs/Qwen3-8B/results_hi.csv"
    # OUTPUT_FILE     = "outputs/Qwen3-8B/test_hi.csv"
    LOG_DIR         = "logs/Qwen3-8B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Hindi"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Define Qwen stop tokens to prevent infinite hallucination loops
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
        project_name="dolly_hi",
        output_dir=LOG_DIR,
        output_file="emissions_hi.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_hi")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[HINDI] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "आप एक सहायक प्रश्न-उत्तर सहायक हैं। "
                    "केवल हिंदी भाषा में उत्तर दें। "
                    "किसी अन्य भाषा का उपयोग न करें। "
                )
            },
            {
                "role": "user",
                "content": (
                    f"निर्देश: {row['instruction']}\n"
                    f"संदर्भ: {row['context']}\n"
                    "प्रश्न का उत्तर केवल हिंदी में दें।"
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
                do_sample=True,             # Turn on sampling
                temperature=0.2,            # Low temp to stay grounded
                top_p=0.9,
                repetition_penalty=1.05,    # Gentle penalty for Indic languages
                eos_token_id=terminators,   # Tell model exactly when to stop
                pad_token_id=tokenizer.pad_token_id,
            )

        # Slice cleanly since batch size is 1
        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()

        results.append({
            "language":      LANGUAGE,
            "instruction":   row["instruction"], # Kept so you can verify output
            "model_output":  response,           # Kept so you can verify output
            "input_words":   len(text.split()),
            "output_words":  len(response.split()),
            "input_tokens":  len(tokenizer.encode(text)),
            "output_tokens": len(tokenizer.encode(response)),
        })

    zeus_stats = monitor.end_window("inference_hi")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")

    print(f"[HINDI] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_hi.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[HINDI] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[HINDI] Results saved → {OUTPUT_FILE}")

################################################################################################################
################################################################################################################

if MODEL_NAME == "meta-llama/Llama-3.2-3B-Instruct":
    OUTPUT_FILE     = "outputs/Llama-3.2-3B/results_hi_base.csv"
    # OUTPUT_FILE     = "outputs/Llama-3.2-3B/test_hi.csv"
    LOG_DIR         = "logs/Llama-3.2-3B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Hindi"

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
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    terminators = [t for t in terminators if t is not None]

    model.eval()
    print("Model loaded.")

    df = pd.read_csv(INPUT_FILE)
    df = df.head(20)
    df["context"] = df["context"].fillna("").astype(str)

    results = []

    monitor = ZeusMonitor(gpu_indices=[0])

    tracker = EmissionsTracker(
        project_name="dolly_hi",
        output_dir=LOG_DIR,
        output_file="emissions_hi_base.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_hi")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[HINDI] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "आप एक सहायक प्रश्न-उत्तर सहायक हैं। "
                    "केवल हिंदी भाषा में उत्तर दें। "
                    "किसी अन्य भाषा का उपयोग न करें। "
                )
            },
            {
                "role": "user",
                "content": (
                    f"निर्देश: {row['instruction']}\n"
                    f"संदर्भ: {row['context']}\n"
                    "प्रश्न का उत्तर केवल हिंदी में दें।"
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

    zeus_stats = monitor.end_window("inference_hi")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")

    print(f"[HINDI] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_hi_base.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[HINDI] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[HINDI] Results saved → {OUTPUT_FILE}")

################################################################################################################
################################################################################################################

if MODEL_NAME == "/home/bt2/22CS10019/lowres-cve/models/Meta-Llama-3-3B-hi-30K-align-tuned":
    OUTPUT_FILE     = "outputs/Llama-3.2-3B/results_hi_align.csv"
    # OUTPUT_FILE     = "outputs/Llama-3.2-3B/test_hi.csv"
    LOG_DIR         = "logs/Llama-3.2-3B"
    MAX_INPUT_LEN   = 2048
    MAX_NEW_TOKENS  = 2048
    LANGUAGE        = "Hindi"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    terminators = [t for t in terminators if t is not None]

    model.eval()
    print("Model loaded.")

    df = pd.read_csv(INPUT_FILE)
    df = df.head(20)
    df["context"] = df["context"].fillna("").astype(str)

    results = []

    monitor = ZeusMonitor(gpu_indices=[0])

    tracker = EmissionsTracker(
        project_name="dolly_hi",
        output_dir=LOG_DIR,
        output_file="emissions_hi_align.csv",
        log_level="error",
        gpu_ids=[0]
    )
    tracker.start()
    monitor.begin_window("inference_hi")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="[HINDI] Processing"):
        messages = [
            {
                "role": "system",
                "content": (
                    "आप एक सहायक प्रश्न-उत्तर सहायक हैं। "
                    "केवल हिंदी भाषा में उत्तर दें। "
                    "किसी अन्य भाषा का उपयोग न करें। "
                )
            },
            {
                "role": "user",
                "content": (
                    f"निर्देश: {row['instruction']}\n"
                    f"संदर्भ: {row['context']}\n"
                    "प्रश्न का उत्तर केवल हिंदी में दें।"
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

    zeus_stats = monitor.end_window("inference_hi")
    emissions = tracker.stop()

    if emissions is None:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: Tracker returned None (Check logs for hardware read errors, but data is saved).")
    else:
        print(f"[{LANGUAGE.upper()}] Total CO₂ emissions: {emissions:.6f} kg")

    print(f"[HINDI] Zeus Energy: {zeus_stats.total_energy} Joules")

    # --- Added Zeus File Saving Logic ---
    zeus_csv_path = os.path.join(LOG_DIR, f"zeus_hi_align.csv")
    zeus_df = pd.DataFrame([{
        "model": MODEL_NAME,
        "language": LANGUAGE,
        "total_energy_joules": zeus_stats.total_energy,
        "time_seconds": zeus_stats.time
    }])
    # Appends to the file if it exists, creates it if it doesn't
    zeus_df.to_csv(zeus_csv_path, mode='a', header=not os.path.exists(zeus_csv_path), index=False)
    print(f"[HINDI] Zeus energy saved → {zeus_csv_path}")
    # ------------------------------------

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[HINDI] Results saved → {OUTPUT_FILE}")

 