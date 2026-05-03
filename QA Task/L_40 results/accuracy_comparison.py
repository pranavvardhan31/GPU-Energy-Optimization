import pandas as pd
import json
import time
from tqdm import tqdm
from google import genai
from google.genai import types
import os

# ✅ Use env variable (DO THIS)
client = genai.Client(api_key="") #<-----insert your api token

def score_answer(instruction, context, reference, model_ans):
    prompt = f"""You are an expert Trilingual evaluator for English/Hindi/Telugu Question Answering tasks.
Read the provided Context, Question, and Ground Truth Reference Answer. 
Then, evaluate the Model's Answer based strictly on FACTUAL ACCURACY and CONCISENESS.

Context: {context}
Question: {instruction}
Ground Truth: {reference}
Model Answer: {model_ans}

Score from 1 to 5:
1: Completely incorrect
2: Major errors
3: Partially correct
4: Mostly correct
5: Perfect

Return JSON: {{"score": int, "reason": str}}
"""
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        
        result = json.loads(response.text)
        return int(result.get("score", 0)), result.get("reason", "")
    
    except Exception as e:
        return 0, f"API Error: {str(e)}"


def main():
    print("Loading datasets...")

    # Ground truth
    orig_df = pd.read_csv("../gpu_energy_project/QA/dolly_hi.csv")

    # ✅ Load 3 models
    model1_df = pd.read_csv("Llama-3.2-3B/results_hi.csv")                  # baseline
    model2_df = pd.read_csv("Qwen3-8B/results_hi.csv") 
    model3_df = pd.read_csv("Qwen3.5-9B/results_hi.csv") 

    # ✅ Merge all 3
    merged = pd.merge(model1_df, model2_df, on="instruction", suffixes=("_m1", "_m2"))
    merged = pd.merge(merged, model3_df, on="instruction")
    merged.rename(columns={"model_output": "model_output_m3"}, inplace=True)

    final_df = pd.merge(merged, orig_df, on="instruction")

    eval_df = final_df.head(20).copy()

    # Store scores
    scores = {"m1": [], "m2": [], "m3": []}
    reasons = {"m1": [], "m2": [], "m3": []}

    print("Starting 3-Model Evaluation...")

    for _, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
        instruction = row["instruction"]
        context = row.get("context", "")
        reference = row["response"]

        model_outputs = {
            "m1": row["model_output_m1"],
            "m2": row["model_output_m2"],
            "m3": row["model_output_m3"]
        }

        for key in ["m1", "m2", "m3"]:
            score, reason = score_answer(
                instruction, context, reference, model_outputs[key]
            )
            scores[key].append(score)
            reasons[key].append(reason)

            time.sleep(1.2)  # rate limit

    # Attach to dataframe
    for key in ["m1", "m2", "m3"]:
        eval_df[f"{key}_score"] = scores[key]
        eval_df[f"{key}_reason"] = reasons[key]

    # ✅ Compute averages
    def avg(lst):
        valid = [x for x in lst if x > 0]
        return sum(valid) / len(valid) if valid else 0

    avg_m1 = avg(scores["m1"])
    avg_m2 = avg(scores["m2"])
    avg_m3 = avg(scores["m3"])

    print("\n" + "="*50)
    print(" FINAL EVALUATION RESULTS (3 MODELS) ")
    print("="*50)
    print(f"Total Evaluated: {len(eval_df)}")
    print(f"Model 1 (Baseline): {avg_m1:.2f} / 5.0")
    print(f"Model 2 (Align):    {avg_m2:.2f} / 5.0")
    print(f"Model 3 (Mean):     {avg_m3:.2f} / 5.0")
    print(f"Align vs Base: {avg_m2 - avg_m1:+.2f}")
    print(f"Mean  vs Base: {avg_m3 - avg_m1:+.2f}")

    # Save
    eval_df.to_csv("gemini_judge_results_3models.csv", index=False, encoding="utf-8-sig")
    print("Saved -> gemini_judge_results_3models.csv")


if __name__ == "__main__":
    main()