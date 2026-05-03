import pandas as pd
import numpy as np

# Load your generated CSVs
df_en = pd.read_csv("Qwen3.5-9B/results_en.csv")
df_hi = pd.read_csv("Qwen3.5-9B/results_hi.csv")
df_te = pd.read_csv("Qwen3.5-9B/results_te.csv")
# df_en = pd.read_csv("test_en.csv")
# df_hi = pd.read_csv("test_hi.csv")
# df_te = pd.read_csv("test_te.csv")

# --- OUTPUT METRICS ---
# 1. Calculate Output Tokens-per-Word
df_en['out_tokens_per_word'] = df_en['output_tokens']/df_en['output_words'].replace(0, 1)
df_hi['out_tokens_per_word'] = df_hi['output_tokens']/df_hi['output_words'].replace(0, 1)
df_te['out_tokens_per_word'] = df_te['output_tokens']/df_te['output_words'].replace(0, 1)

# 2. Calculate Output Token Expansion (Paired against English)
df_hi['out_expansion_vs_en'] = df_hi['output_tokens']/df_en['output_tokens'].replace(0, 1)
df_te['out_expansion_vs_en'] = df_te['output_tokens']/df_en['output_tokens'].replace(0, 1)


# --- INPUT METRICS ---
# 3. Calculate Input Tokens-per-Word
df_en['in_tokens_per_word'] = df_en['input_tokens']/df_en['input_words'].replace(0, 1)
df_hi['in_tokens_per_word'] = df_hi['input_tokens']/df_hi['input_words'].replace(0, 1)
df_te['in_tokens_per_word'] = df_te['input_tokens']/df_te['input_words'].replace(0, 1)

# 4. Calculate Input Token Expansion (Paired against English)
df_hi['in_expansion_vs_en'] = df_hi['input_tokens']/df_en['input_tokens'].replace(0, 1)
df_te['in_expansion_vs_en'] = df_te['input_tokens']/df_en['input_tokens'].replace(0, 1)


# --- AGGREGATION & DISPLAY ---
metrics = {
    "Metric": [
        "--- INPUT METRICS ---",
        "Median Input Tokens",
        "Median Input Words",
        "Median Input Tokens per Word",
        "Input Token Expansion (vs EN)",
        "--- OUTPUT METRICS ---",
        "Median Output Tokens", 
        "Median Output Words", 
        "Median Output Tokens per Word", 
        "Output Token Expansion (vs EN)"
    ],
    "English": [
        "",
        df_en['input_tokens'].median(),
        df_en['input_words'].median(),
        round(df_en['in_tokens_per_word'].median(), 2),
        "1.0x (Baseline)",
        "",
        df_en['output_tokens'].median(),
        df_en['output_words'].median(),
        round(df_en['out_tokens_per_word'].median(), 2),
        "1.0x (Baseline)"
    ],
    "Hindi": [
        "",
        df_hi['input_tokens'].median(),
        df_hi['input_words'].median(),
        round(df_hi['in_tokens_per_word'].median(), 2),
        f"{round(df_hi['in_expansion_vs_en'].median(), 2)}x",
        "",
        df_hi['output_tokens'].median(),
        df_hi['output_words'].median(),
        round(df_hi['out_tokens_per_word'].median(), 2),
        f"{round(df_hi['out_expansion_vs_en'].median(), 2)}x"
    ],
    "Telugu": [
        "",
        df_te['input_tokens'].median(),
        df_te['input_words'].median(),
        round(df_te['in_tokens_per_word'].median(), 2),
        f"{round(df_te['in_expansion_vs_en'].median(), 2)}x",
        "",
        df_te['output_tokens'].median(),
        df_te['output_words'].median(),
        round(df_te['out_tokens_per_word'].median(), 2),
        f"{round(df_te['out_expansion_vs_en'].median(), 2)}x"
    ]
}

comparison_table = pd.DataFrame(metrics)
print("\n" + "="*72)
print(" INPUT, OUTPUT - WORDS & TOKENS COMPARISON TABLE")
print("="*72)
print(comparison_table.to_markdown(index=False))
print("="*72 + "\n")
# print(comparison_table.to_markdown(index=False))

############################################################################################################
############################################################################################################
############################################################################################################

# import pandas as pd
# import numpy as np

# # Load your generated CSVs
# df_hi_base = pd.read_csv("Llama-3.2-3B/results_hi.csv")
# df_hi_align = pd.read_csv("Llama-3.2-3B/hindi-tuned/results_hi_align.csv")
# df_hi_mean = pd.read_csv("Llama-3.2-3B/hindi-tuned/results_hi_mean.csv")
# # df_en = pd.read_csv("test_en.csv")
# # df_hi_align = pd.read_csv("test_hi.csv")
# # df_hi_mean = pd.read_csv("test_te.csv")

# # --- OUTPUT METRICS ---
# # 1. Calculate Output Tokens-per-Word
# df_hi_base['out_tokens_per_word'] = df_hi_base['output_tokens']/df_hi_base['output_words'].replace(0, 1)
# df_hi_align['out_tokens_per_word'] = df_hi_align['output_tokens']/df_hi_align['output_words'].replace(0, 1)
# df_hi_mean['out_tokens_per_word'] = df_hi_mean['output_tokens']/df_hi_mean['output_words'].replace(0, 1)

# # 2. Calculate Output Token Expansion (Paired against English)
# df_hi_align['out_expansion_vs_base'] = df_hi_align['output_tokens']/df_hi_base['output_tokens'].replace(0, 1)
# df_hi_mean['out_expansion_vs_base'] = df_hi_mean['output_tokens']/df_hi_base['output_tokens'].replace(0, 1)


# # --- INPUT METRICS ---
# # 3. Calculate Input Tokens-per-Word
# df_hi_base['in_tokens_per_word'] = df_hi_base['input_tokens']/df_hi_base['input_words'].replace(0, 1)
# df_hi_align['in_tokens_per_word'] = df_hi_align['input_tokens']/df_hi_align['input_words'].replace(0, 1)
# df_hi_mean['in_tokens_per_word'] = df_hi_mean['input_tokens']/df_hi_mean['input_words'].replace(0, 1)

# # 4. Calculate Input Token Expansion (Paired against English)
# df_hi_align['in_expansion_vs_base'] = df_hi_align['input_tokens']/df_hi_base['input_tokens'].replace(0, 1)
# df_hi_mean['in_expansion_vs_base'] = df_hi_mean['input_tokens']/df_hi_base['input_tokens'].replace(0, 1)


# # --- AGGREGATION & DISPLAY ---
# metrics = {
#     "Metric": [
#         "--- INPUT METRICS ---",
#         "Median Input Tokens",
#         "Median Input Words",
#         "Median Input Tokens per Word",
#         "Input Token Expansion (vs Base)",
#         "--- OUTPUT METRICS ---",
#         "Median Output Tokens", 
#         "Median Output Words", 
#         "Median Output Tokens per Word", 
#         "Output Token Expansion (vs Base)"
#     ],
#     "Baseline": [
#         "",
#         df_hi_base['input_tokens'].median(),
#         df_hi_base['input_words'].median(),
#         round(df_hi_base['in_tokens_per_word'].median(), 2),
#         "1.0x (Baseline)",
#         "",
#         df_hi_base['output_tokens'].median(),
#         df_hi_base['output_words'].median(),
#         round(df_hi_base['out_tokens_per_word'].median(), 2),
#         "1.0x (Baseline)"
#     ],
#     "Align-Tuned": [
#         "",
#         df_hi_align['input_tokens'].median(),
#         df_hi_align['input_words'].median(),
#         round(df_hi_align['in_tokens_per_word'].median(), 2),
#         f"{round(df_hi_align['in_expansion_vs_base'].median(), 2)}x",
#         "",
#         df_hi_align['output_tokens'].median(),
#         df_hi_align['output_words'].median(),
#         round(df_hi_align['out_tokens_per_word'].median(), 2),
#         f"{round(df_hi_align['out_expansion_vs_base'].median(), 2)}x"
#     ],
#     "Mean-Tuned": [
#         "",
#         df_hi_mean['input_tokens'].median(),
#         df_hi_mean['input_words'].median(),
#         round(df_hi_mean['in_tokens_per_word'].median(), 2),
#         f"{round(df_hi_mean['in_expansion_vs_base'].median(), 2)}x",
#         "",
#         df_hi_mean['output_tokens'].median(),
#         df_hi_mean['output_words'].median(),
#         round(df_hi_mean['out_tokens_per_word'].median(), 2),
#         f"{round(df_hi_mean['out_expansion_vs_base'].median(), 2)}x"
#     ]
# }

# comparison_table = pd.DataFrame(metrics)
# print("\n" + "="*84)
# print(" INPUT, OUTPUT - WORDS & TOKENS COMPARISON TABLE")
# print("="*84)
# print(comparison_table.to_markdown(index=False))
# print("="*84 + "\n")
# # print(comparison_table.to_markdown(index=False))