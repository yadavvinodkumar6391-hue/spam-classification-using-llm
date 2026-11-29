# spam-classification-using-llm
# Spam Classification Using a Small Language Model (GPT-2 124M)

Fine-tuning a ground-up PyTorch implementation of GPT-2 (124M parameters, 12 transformer blocks), initialized with OpenAI's pretrained weights, to classify SMS messages as **spam** or **not spam**.

**Tech stack:** Python, PyTorch, tiktoken, NumPy, pandas, Matplotlib

---

[Run the notebook in Google Colab](https://colab.research.google.com/drive/1qq08-UizGrHCTEgMzlh74BHhl6QkX2Ad?usp=sharing)
---
addition link
[Run the notebook in Google Colab](https://colab.research.google.com/drive/1PO_h4PgquaRm9gs3RZeNLSssp-ORVCJ9?usp=sharing)
## Highlights

- **GPT-2 built from scratch** in PyTorch: multi-head causal attention, LayerNorm, GELU feed-forward, residual connections, and 12 stacked transformer blocks.
- **Custom weight-loading script** that maps OpenAI's original TensorFlow GPT-2 checkpoint onto the PyTorch model, with shape checks on every assignment.
- **Automated data pipeline** using pandas and tiktoken: download, class balancing, reproducible train/validation/test splits, tokenization, and dynamic padding with `<|endoftext|>`.
- **Classification fine-tuning**: the language-model head is replaced with a 2-class linear head, the backbone is frozen, and only the last transformer block and final LayerNorm are trained along with the new head.
- **Evaluation pipeline** reporting loss and accuracy across the train, validation, and test splits.

## Results

| Split | Accuracy |
|---|---|
| Training | 97.21% |
| Validation | 97.32% |
| Test | 95.67% |

The small gap between training and test accuracy indicates strong generalization with minimal overfitting.

## How It Works

### 1. Loading pretrained OpenAI weights
OpenAI's GPT-2 checkpoint is downloaded and read into a nested dictionary of NumPy arrays. `load_weights_into_gpt` maps those arrays onto the PyTorch model: the fused QKV matrix is split into separate query, key and value weights, and linear weights are transposed to match PyTorch's layout. The `assign` helper raises an error on any shape mismatch. The token-embedding matrix is reused for the output layer (weight tying), as in the original model.

### 2. Data pipeline
- **Dataset:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Balancing:** "ham" messages are undersampled to match the number of "spam" messages (747 per class).
- **Split:** 70% train / 10% validation / 20% test, shuffled with a fixed seed for reproducibility.
- **Tokenization:** GPT-2 BPE via `tiktoken`.
- **Padding:** every message is padded with the `<|endoftext|>` token (ID 50256) to the longest training sequence (120 tokens). Validation and test sets are padded or truncated to the same length.
- **Loading:** a custom PyTorch `Dataset` (`SpamDataset`) and `DataLoader`s with batch size 8.

### 3. Fine-tuning for sequence classification
1. Freeze all model parameters.
2. Replace `out_head` (768 → 50,257) with a new `Linear(768, 2)` layer.
3. Unfreeze the last transformer block and the final LayerNorm.
4. Compute cross-entropy loss on the **last token's** output only, since in a causal model the last token has attended to the entire message.
5. Train with AdamW (`lr=5e-5`, `weight_decay=0.1`) for 5 epochs.

### 4. Evaluation
Loss and accuracy are tracked during training and plotted. Final metrics are computed on the full train, validation, and test sets.

## Repository Structure

```
.
├── Spam_Classification_GPT2_clean.ipynb   # End-to-end notebook
├── README.md
└── review_classifier.pth                  # Saved fine-tuned weights (generated after training)
```

## Getting Started

### Requirements
```bash
pip install torch tiktoken pandas numpy matplotlib tqdm requests tensorflow
```
TensorFlow is only needed to read OpenAI's original checkpoint files.

### Run
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
jupyter notebook Spam_Classification_GPT2_clean.ipynb
```
Run the cells from top to bottom. The notebook downloads the dataset and the GPT-2 weights automatically. A GPU is recommended; training takes under a minute on a modern GPU and several minutes on a laptop CPU.

### Inference example
```python
classify_review(
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    model, tokenizer, device, max_length=train_dataset.max_length
)
# -> "spam"
```

## Acknowledgements
- Model architecture and weight-loading approach follow Sebastian Raschka's *Build a Large Language Model (From Scratch)*.
- GPT-2 weights released by OpenAI.
- SMS Spam Collection dataset from the UCI Machine Learning Repository.
