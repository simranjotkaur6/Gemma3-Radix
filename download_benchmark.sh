#!/bin/bash
# Download llava-bench-in-the-wild dataset

set -e

DATASET_NAME="lmms-lab/llava-bench-in-the-wild"
DATASET_DIR="benchmark_data"

echo "Downloading llava-bench-in-the-wild dataset..."

cd "$(dirname "$0")"
mkdir -p "$DATASET_DIR"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Python3 is required. Please install it first."
    exit 1
fi

# Install huggingface_hub if not available
python3 -m pip install --user huggingface_hub datasets -q

# Download the dataset
python3 << EOF
from datasets import load_dataset
import os

dataset_dir = "$DATASET_DIR"
os.makedirs(dataset_dir, exist_ok=True)

print("Loading dataset from HuggingFace...")
# Try test split first, fall back to train if test doesn't exist
try:
    dataset = load_dataset("$DATASET_NAME", split="test")
except:
    dataset = load_dataset("$DATASET_NAME", split="train")

print(f"Dataset loaded. Number of samples: {len(dataset)}")
print(f"Saving to {dataset_dir}...")

# Save the dataset
dataset.save_to_disk(dataset_dir)
print("Dataset saved successfully!")
EOF

echo "Dataset downloaded to $DATASET_DIR"

