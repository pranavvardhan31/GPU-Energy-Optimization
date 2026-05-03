import os
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

def main():
    print("Loading English xlsum dataset...")
    # Load the first 500 rows of the English dataset
    dataset = load_dataset("csebuetnlp/xlsum", "english", split="train[:500]")

    # 1. Save the pure English version
    eng_df = pd.DataFrame(dataset)[['text', 'summary']]
    
    os.makedirs("xlsum", exist_ok=True)
    eng_csv_path = "xlsum/xlsum_english_500.csv"
    eng_df.to_csv(eng_csv_path, index=False, encoding='utf-8')
    print(f"✅ Saved 500 English rows to {eng_csv_path}")

    # 2. Setup NLLB Translation Model
    print("Loading NLLB-200-distilled-600M for translation...")
    model_name = "facebook/nllb-200-distilled-600M"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    # Convert the exact Hindi (Devanagari) token ID safely
    hindi_lang_id = tokenizer.convert_tokens_to_ids("hin_Deva")

    def translate_batch(texts, max_len):
        inputs = tokenizer(
            texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=max_len
        ).to(device)
        
        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs, 
                forced_bos_token_id=hindi_lang_id, 
                max_length=max_len,
                # --- ANTI-REPETITION SAFEGUARDS ---
                num_beams=4,               # 4 parallel paths to find the best sentence
                repetition_penalty=1.5,    # Strongly punishes repeating words
                no_repeat_ngram_size=3,    # Forbids repeating any 3-word chunk
                early_stopping=True        # Stops generating when a full sentence ends
            )
        return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

    print("Starting Batch Translation...")
    batch_size = 8 # Process 8 articles/summaries at a time
    
    texts = eng_df['text'].tolist()
    summaries = eng_df['summary'].tolist()
    
    translated_texts = []
    translated_summaries = []

    # Translate Articles
    for i in tqdm(range(0, len(texts), batch_size), desc="Translating Articles"):
        batch_texts = texts[i:i + batch_size]
        translated_texts.extend(translate_batch(batch_texts, max_len=1024))
        
    # Translate Summaries
    for i in tqdm(range(0, len(summaries), batch_size), desc="Translating Summaries"):
        batch_summaries = summaries[i:i + batch_size]
        translated_summaries.extend(translate_batch(batch_summaries, max_len=256))

    # 3. Save the translated Hindi version
    hin_df = pd.DataFrame({
        "text": translated_texts,
        "summary": translated_summaries
    })
    
    hin_csv_path = "xlsum/xlsum_hindi_translated_500.csv"
    hin_df.to_csv(hin_csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ Saved 500 translated Hindi rows to {hin_csv_path}")
    print("Translation pipeline complete!")

if __name__ == "__main__":
    main()