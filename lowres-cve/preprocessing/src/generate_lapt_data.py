from datasets import load_dataset
from transformers import AutoTokenizer

# def group_texts(examples: dict, block_size=128, eos_id=2):
#     # Concatenate all texts.
#     concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
#     total_length = len(concatenated_examples[list(examples.keys())[0]])
    
#     # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
#     # customize this part to your needs.
#     if total_length >= block_size:
#         total_length = (total_length // block_size) * block_size
#     else:
#         # add padding
#         for k, v in concatenated_examples.items():
#             concatenated_examples[k] = v + [eos_id] * (block_size - len(v))
#         total_length = block_size
    
#     # Split by chunks of block_size.
#     result = {
#         k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
#         for k, t in concatenated_examples.items()
#     }
#     result["labels"] = result["input_ids"].copy()    
#     return result

def group_texts(examples: dict, block_size=128, eos_id=None):
    result = {
        "input_ids": examples["input_ids"],
        "attention_mask": examples["attention_mask"],
    }
    result["labels"] = result["input_ids"].copy()
    return result


def main(args):
    # Load the dataset
    print("Loading dataset...")
    dataset = load_dataset(
        "text", 
        data_files={"train": args.data_path},
        cache_dir=args.datasets_cache_dir,
        split="train"
    )

    # Load the tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name_or_path,
        cache_dir=args.tokenizer_cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize the dataset
    print("Tokenizing the dataset...")

#<-----changed from here to..............
    # def tokenize_and_append_eos(examples):
    #     tokenized = tokenizer(examples["text"])
    #     # Add the EOS token to the end of every individual document
    #     for i in range(len(tokenized["input_ids"])):
    #         tokenized["input_ids"][i].append(tokenizer.eos_token_id)
    #         tokenized["attention_mask"][i].append(1)
    #     return tokenized

    # def tokenize_and_append_eos(examples):
    #     all_input_ids = []
    #     all_attention_mask = []
        
    #     for text in examples["text"]:
    #         # Wrap raw Hindi text as an "assistant" turn inside the chat template.
    #         # This preserves the instruct model's understanding of conversation structure
    #         # while still exposing it to Hindi vocabulary.
    #         text = text.strip()
    #         if not text:
    #             continue
            
    #         messages = [
    #             {
    #                 "role": "user",
    #                 "content": "निम्नलिखित पाठ को पढ़ें।"  # "Read the following text."
    #             },
    #             {
    #                 "role": "assistant", 
    #                 "content": text.strip()
    #             }
    #         ]
    #         formatted = tokenizer.apply_chat_template(
    #             messages,
    #             tokenize=False,
    #             add_generation_prompt=False,
    #         )
    #         enc = tokenizer(
    #             formatted,
    #             truncation=True,
    #             max_length=args.max_length,  # use your existing block_size arg
    #             padding=False,
    #         )
    #         # EOS is already appended by the chat template (<|eot_id|>)
    #         # so we do NOT manually append tokenizer.eos_token_id again
    #         all_input_ids.append(enc["input_ids"])
    #         all_attention_mask.append(enc["attention_mask"])
        
    #     return {
    #         "input_ids": all_input_ids,
    #         "attention_mask": all_attention_mask,
    #     }

    def tokenize_and_append_eos(examples):
        enc = tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )

        # append EOS to every sequence
        for i in range(len(enc["input_ids"])):
            enc["input_ids"][i].append(tokenizer.eos_token_id)
            enc["attention_mask"][i].append(1)

        return enc

    dataset = dataset.map(
        tokenize_and_append_eos, #(lambda examples: tokenizer(examples["text"]))
        batched=True,
        num_proc=8,
        remove_columns=dataset.column_names,
    )
#<-----------here

    # Group the texts
    print("Grouping the texts...")
    dataset = dataset.map(
        lambda examples: group_texts(examples, args.max_length, tokenizer.eos_token_id),
        batched=True, 
        num_proc=8
    )

    # Save the tokenized dataset to a file
    print("Saving tokenized dataset...")
    dataset.save_to_disk(args.output_data_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path", 
        type=str, 
        required=True, 
        help="Path to the input data file"
    )
    parser.add_argument(
        "--output_data_path", 
        type=str, 
        required=True, 
        help="Path to the output data file"
    )
    parser.add_argument(
        "--datasets_cache_dir", 
        type=str, 
        default=None,
        help="Directory to cache datasets"
    )
    parser.add_argument(
        "--tokenizer_name_or_path", 
        type=str, 
        required=True,
        help="Name or path of the tokenizer to use"
    )
    parser.add_argument(
        "--tokenizer_cache_dir", 
        type=str, 
        default=None,
        help="Directory to cache tokenizers"
    )
    parser.add_argument(
        "--num_workers", 
        type=int, 
        default=4, 
        help="Number of worker processes to use"
    )
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=2048, 
        help="Maximum length of the tokenized sequences"
    )
    args = parser.parse_args()
    main(args)
