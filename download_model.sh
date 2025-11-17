#!/bin/bash
# Download Gemma 3 12B multimodal model

set -e

MODEL_NAME="ggml-org/gemma-3-12b-it-GGUF"
MODEL_DIR="models"

echo "Downloading Gemma 3 12B model..."
cd "$(dirname "$0")/llama.cpp"

# Create models directory if it doesn't exist
mkdir -p "../$MODEL_DIR"

# Use llama-server to download the model (it supports -hf flag)
echo "Using llama-server to download model from HuggingFace..."
./build/bin/llama-server -hf "$MODEL_NAME" --port 8080 &
SERVER_PID=$!

# Wait a bit for the model to start downloading
sleep 5

# Kill the server (model should be cached)
kill $SERVER_PID 2>/dev/null || true

echo "Model download initiated. Check ~/.cache/huggingface/ for downloaded files."
echo "Alternatively, you can manually download from: https://huggingface.co/$MODEL_NAME"



