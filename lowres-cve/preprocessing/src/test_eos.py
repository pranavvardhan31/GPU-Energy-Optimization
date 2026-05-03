from transformers import AutoTokenizer

# Load the exact tokenizer you are using
tokenizer_path = "/home/bt2/22CS10019/lowres-cve/models/Meta-Llama-3-3B-hi-30K-align-tuned"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

# A dummy Hindi chunk (simulating one block from cc100)
dummy_hindi_chunk = "भारत एक विशाल और विविध देश है, जहां कई भाषाएं बोली जाती हैं।"

# The exact mock conversation we are putting into generate_lapt_data.py
messages = [
    {"role": "user", "content": "Continue the following text:"},
    {"role": "assistant", "content": dummy_hindi_chunk}
]

# Run the template
token_ids = tokenizer.apply_chat_template(messages, tokenize=True)

# Decode it to see the raw string with all special tokens visible
decoded_string = tokenizer.decode(token_ids)

print("=== EXACT TEXT THE MODEL WILL SEE DURING TRAINING ===")
print(decoded_string)

print("\n=== BOUNDARY CHECK ===")
if "<|eot_id|>" in decoded_string:
    print("SUCCESS: The <|eot_id|> token is natively embedded!")
else:
    print("FAIL: Stop token missing.")