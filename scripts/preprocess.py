"""
scripts/preprocess.py

Downloads PubMedQA from HuggingFace and formats each example into an
instruction-tuning prompt that looks like:

    ### Instruction:
    Answer the following biomedical question based on the provided context.
    Respond with yes, no, or maybe, then explain your reasoning.

    ### Context:
    {abstract text}

    ### Question:
    {research question}

    ### Answer:
    {yes/no/maybe}. {long_answer explanation}

This format teaches the model: (1) read the abstract, (2) answer the question,
(3) explain why. The SFTTrainer will handle tokenization during training.
"""

from datasets import load_dataset #type:ignore
import json
import os

# ── Prompt template ──────────────────────────────────────────────────
TEMPLATE = """### Instruction:
Answer the following biomedical question based on the provided context.
Respond with yes, no, or maybe, then explain your reasoning.

### Context:
{context}

### Question:
{question}

### Answer:
{answer}"""


def format_example(example):
    """Convert one PubMedQA example into an instruction-tuning prompt."""

    # Context is a list of strings (one per paragraph of the abstract)
    context = " ".join(example["context"]["contexts"])

    # Combine the short answer (yes/no/maybe) with the long explanation
    short_answer = example["final_decision"]
    long_answer = example["long_answer"]
    answer = f"{short_answer}. {long_answer}"

    return {
        "text": TEMPLATE.format(
            context=context,
            question=example["question"],
            answer=answer,
        )
    }


def main():
    print("Downloading PubMedQA from HuggingFace...")

    # Training data: 211K auto-labeled examples
    train_ds = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")
    print(f"  Train examples: {len(train_ds)}")

    # Test data: 1K expert-labeled examples
    test_ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    print(f"  Test examples (expert-labeled): {len(test_ds)}")

    # Format into instruction-tuning prompts
    print("Formatting prompts...")
    train_formatted = train_ds.map(format_example, remove_columns=train_ds.column_names)
    test_formatted = test_ds.map(format_example, remove_columns=test_ds.column_names)

    # Save to disk
    os.makedirs("data", exist_ok=True)
    train_formatted.save_to_disk("data/train")
    test_formatted.save_to_disk("data/test")

    # Also save a few examples as JSON so you can eyeball them
    samples = [train_formatted[i] for i in range(3)]
    with open("data/sample_prompts.json", "w") as f:
        json.dump(samples, f, indent=2)

    print("Done! Saved to data/train and data/test")
    print(f"\nSample prompt:\n{'='*60}")
    print(samples[0]["text"][:500] + "...")


if __name__ == "__main__":
    main()