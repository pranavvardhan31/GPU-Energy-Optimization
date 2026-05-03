import torch
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from IndicTransToolkit.processor import IndicProcessor
import config
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

if(config.MODEL_NAME == "facebook/nllb-200-distilled-600M"):

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_NAME).to(device)

    dataset = load_dataset("databricks/databricks-dolly-15k")
    data = dataset["train"]

    if config.MAX_SAMPLES:
        data = data.select(range(config.MAX_SAMPLES))

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)


    def translate_batch(texts, target_lang):

        tokenizer.src_lang = config.SOURCE_LANG

        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.MAX_LENGTH
        ).to(device)

        generated_tokens = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
            max_length=config.MAX_LENGTH
        )

        return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)


    en_rows = []
    hi_rows = []
    te_rows = []

    for i in tqdm(range(0, len(data), config.BATCH_SIZE)):

        batch = data[i:i + config.BATCH_SIZE]

        instructions = batch["instruction"]
        contexts = batch["context"]
        responses = batch["response"]

        # translate
        instr_hi = translate_batch(instructions, config.TARGET_LANGS["hindi"])
        ctx_hi = translate_batch(contexts, config.TARGET_LANGS["hindi"])
        resp_hi = translate_batch(responses, config.TARGET_LANGS["hindi"])

        instr_te = translate_batch(instructions, config.TARGET_LANGS["telugu"])
        ctx_te = translate_batch(contexts, config.TARGET_LANGS["telugu"])
        resp_te = translate_batch(responses, config.TARGET_LANGS["telugu"])

        for j in range(len(instructions)):

            en_rows.append({
                "instruction": instructions[j],
                "context": contexts[j],
                "response": responses[j]
            })

            hi_rows.append({
                "instruction": instr_hi[j],
                "context": ctx_hi[j],
                "response": resp_hi[j]
            })

            te_rows.append({
                "instruction": instr_te[j],
                "context": ctx_te[j],
                "response": resp_te[j]
            })


    pd.DataFrame(en_rows).to_csv("outputs/dolly_en.csv", index=False)
    pd.DataFrame(hi_rows).to_csv("outputs/dolly_hi.csv", index=False)
    pd.DataFrame(te_rows).to_csv("outputs/dolly_te.csv", index=False)

    print("Translation complete")

# if(config.MODEL_NAME == "ai4bharat/indictrans2-en-indic-dist-200M"):
    
#     tokenizer = AutoTokenizer.from_pretrained(
#         config.MODEL_NAME,
#         trust_remote_code=True
#     )
#     model = AutoModelForSeq2SeqLM.from_pretrained(
#         config.MODEL_NAME,
#         trust_remote_code=True,
#         torch_dtype=torch.float16 if device == "cuda" else torch.float32,
#     ).to(device)
#     model.eval()

#     # IndicProcessor handles script-level pre/post processing for Indic languages
#     # This is mandatory for IndicTrans2 — skipping it gives garbage output
#     ip = IndicProcessor(inference=True)

#     print("Model loaded successfully")
#     dataset = load_dataset("databricks/databricks-dolly-15k")
#     data = dataset["train"]

#     if config.MAX_SAMPLES:
#         data = data.select(range(config.MAX_SAMPLES))

#     os.makedirs(config.OUTPUT_DIR, exist_ok=True)


#     def translate_batch(texts, tgt_lang):
#         """Translate a list of English strings to tgt_lang using IndicTrans2."""

#         # preprocess: normalizes unicode, adds lang tags, handles script-specific rules
#         batch = ip.preprocess_batch(texts, src_lang=config.SOURCE_LANG, tgt_lang=tgt_lang)

#         encoded = tokenizer(
#             batch,
#             return_tensors="pt",
#             padding=True,
#             truncation=True,
#             max_length=config.MAX_LENGTH
#         ).to(device)

#         with torch.no_grad():
#             generated_tokens = model.generate(
#                 **encoded,
#                 num_beams=5,
#                 num_return_sequences=1,
#                 max_length=config.MAX_LENGTH,
#             )

#         # postprocess: decodes tokens and cleans up Indic script artifacts
#         translations = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
#         translations = ip.postprocess_batch(translations, lang=tgt_lang)

#         return translations


#     en_rows, hi_rows, te_rows = [], [], []

#     for i in tqdm(range(0, len(data), config.BATCH_SIZE), desc="Translating"):
#         batch = data[i : i + config.BATCH_SIZE]

#         instructions = batch["instruction"]
#         contexts     = batch["context"]
#         responses    = batch["response"]

#         # translate each field for both languages
#         instr_hi = translate_batch(instructions, config.TARGET_LANGS["hindi"])
#         ctx_hi   = translate_batch(contexts,     config.TARGET_LANGS["hindi"])
#         resp_hi  = translate_batch(responses,    config.TARGET_LANGS["hindi"])

#         instr_te = translate_batch(instructions, config.TARGET_LANGS["telugu"])
#         ctx_te   = translate_batch(contexts,     config.TARGET_LANGS["telugu"])
#         resp_te  = translate_batch(responses,    config.TARGET_LANGS["telugu"])

#         for j in range(len(instructions)):
#             en_rows.append({"instruction": instructions[j], "context": contexts[j], "response": responses[j]})
#             hi_rows.append({"instruction": instr_hi[j],     "context": ctx_hi[j],   "response": resp_hi[j]})
#             te_rows.append({"instruction": instr_te[j],     "context": ctx_te[j],   "response": resp_te[j]})

#     pd.DataFrame(en_rows).to_csv(f"{config.OUTPUT_DIR}/dolly_en.csv", index=False)
#     pd.DataFrame(hi_rows).to_csv(f"{config.OUTPUT_DIR}/dolly_hi.csv", index=False)
#     pd.DataFrame(te_rows).to_csv(f"{config.OUTPUT_DIR}/dolly_te.csv", index=False)

#     print("Translation complete")