# biomedical-llm

A fine-tuned LLM for answering biomedical research questions.

Mistral 7B fine-tuned with QLoRA on the [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) dataset. Given a biomedical research abstract and a yes/no/maybe question, the model reads the abstract and answers the question.


## Method

- **Base model:** Mistral 7B (4-bit quantized)
- **Fine-tuning:** QLoRA via PEFT — freeze the base model, train small adapter layers
- **Dataset:** PubMedQA (~211K auto-generated + 1K expert-labeled examples)
- **Hardware:** Google Colab T4 GPU (free tier)

## Repo structure

```
biomedical-llm/
├── configs/           # Training hyperparameters
├── data/              # Data loading and preprocessing
├── notebooks/         # Colab training notebook
├── scripts/           # Preprocessing, training, evaluation, inference
└── requirements.txt
```

## Setup (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Preprocess the dataset
python scripts/preprocess.py

# 2. Train on Colab (see notebooks/train.ipynb)

# 3. Run inference locally
python scripts/inference.py --adapter-path ./outputs/adapter
```

## Results

_Coming soon — baseline vs. fine-tuned accuracy on PubMedQA test set._