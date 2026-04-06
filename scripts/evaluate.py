"""
scripts/evaluate.py

Evaluates the fine-tuned model on the PubMedQA expert-labeled test set (1K examples).
Measures accuracy on yes/no/maybe classification.

Usage:
    python scripts/evaluate.py --adapter-path ./outputs/adapter --num-examples 100

Requires a GPU (run on Colab or a machine with CUDA).
"""

import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

PROMPT_TEMPLATE = """### Instruction:
Answer the following biomedical question based on the provided context.
Respond with yes, no, or maybe, then explain your reasoning.

### Context:
{context}

### Question:
{question}

### Answer:
"""


def load_model(adapter_path):
    """Load base Mistral 7B in 4-bit and merge the LoRA adapter."""

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        "mistralai/Mistral-7B-v0.3",
        quantization_config=bnb_config,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def extract_decision(generated_text):
    """Pull out the yes/no/maybe from the generated answer."""
    first_word = generated_text.strip().lower().split(".")[0].split(",")[0].split()[0] if generated_text.strip() else ""
    if first_word in ["yes", "no", "maybe"]:
        return first_word
    # Check if yes/no/maybe appears anywhere in first 20 chars
    start = generated_text[:20].lower()
    for label in ["yes", "no", "maybe"]:
        if label in start:
            return label
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", default="./outputs/adapter")
    parser.add_argument("--num-examples", type=int, default=100,
                        help="Number of test examples to evaluate (max 1000)")
    args = parser.parse_args()

    print("Loading model...")
    model, tokenizer = load_model(args.adapter_path)

    print("Loading PubMedQA test set...")
    test_ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")

    num_examples = min(args.num_examples, len(test_ds))
    print(f"Evaluating on {num_examples} examples...\n")

    correct = 0
    total = 0
    results = {"yes": {"correct": 0, "total": 0},
               "no": {"correct": 0, "total": 0},
               "maybe": {"correct": 0, "total": 0}}

    for i in range(num_examples):
        example = test_ds[i]
        context = " ".join(example["context"]["contexts"])
        question = example["question"]
        true_answer = example["final_decision"].lower()

        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.1,  # low temp for evaluation (more deterministic)
                do_sample=True,
            )

        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        predicted = extract_decision(generated)

        is_correct = predicted == true_answer
        if is_correct:
            correct += 1
        total += 1

        if true_answer in results:
            results[true_answer]["total"] += 1
            if is_correct:
                results[true_answer]["correct"] += 1

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{num_examples}] Running accuracy: {correct/total:.1%}")

    print(f"\n{'='*50}")
    print(f"RESULTS ({num_examples} examples)")
    print(f"{'='*50}")
    print(f"Overall accuracy: {correct}/{total} = {correct/total:.1%}")
    print(f"\nPer-class breakdown:")
    for label, counts in results.items():
        if counts["total"] > 0:
            acc = counts["correct"] / counts["total"]
            print(f"  {label:6s}: {counts['correct']}/{counts['total']} = {acc:.1%}")


if __name__ == "__main__":
    main()
