"""
scripts/inference.py

Loads Mistral 7B + the fine-tuned LoRA adapter and answers a biomedical
question given a research abstract as context.

Usage:
    python scripts/inference.py --adapter-path ./outputs/adapter

Requires a GPU (run on Colab or a machine with CUDA).
"""

import argparse
import torch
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

    print("Loading base model in 4-bit...")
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

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token

    print("Model ready!")
    return model, tokenizer


def answer_question(model, tokenizer, context, question):
    """Given a context and question, generate an answer."""

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
        )

    # Decode only the generated part (not the prompt)
    generated = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", default="./outputs/adapter")
    args = parser.parse_args()

    model, tokenizer = load_model(args.adapter_path)

    # Example: paste your own abstract and question here
    context = (
        "Recent studies have shown that regular consumption of green tea "
        "is associated with reduced markers of systemic inflammation in "
        "adults aged 30-60. A randomized controlled trial of 500 participants "
        "over 12 weeks demonstrated significant decreases in C-reactive protein "
        "and IL-6 levels in the green tea group compared to placebo. However, "
        "the effect was attenuated in participants with pre-existing inflammatory "
        "conditions."
    )
    question = "Does green tea consumption reduce inflammation in healthy adults?"

    print(f"\nQuestion: {question}")
    print(f"Context: {context[:100]}...")
    print(f"\nModel answer: {answer_question(model, tokenizer, context, question)}")


if __name__ == "__main__":
    main()
