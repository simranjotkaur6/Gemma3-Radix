#!/bin/bash
# Run full benchmark comparison: Baseline vs RadixAttention

set -e

echo "═══════════════════════════════════════════════════════════════"
echo "  FULL BENCHMARK COMPARISON: Baseline vs RadixAttention"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Check if server is running
if ! curl -s http://localhost:8080/health > /dev/null 2>&1; then
    echo "❌ Error: Server is not running on http://localhost:8080"
    echo ""
    echo "Please start the server first:"
    echo "  cd llama.cpp"
    echo "  ./build/bin/llama-server -hf ggml-org/gemma-3-12b-it-GGUF --port 8080"
    echo ""
    exit 1
fi

echo "✅ Server is running"
echo ""

# Check if dataset exists
if [ ! -d "benchmark_data" ]; then
    echo "❌ Error: Dataset not found. Please run:"
    echo "  ./download_benchmark.sh"
    echo ""
    exit 1
fi

echo "✅ Dataset found"
echo ""

# Ask user for number of samples
read -p "Enter number of samples to test (default: 60 for full dataset): " NUM_SAMPLES
NUM_SAMPLES=${NUM_SAMPLES:-60}

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  STEP 1: Running Baseline Benchmark"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Note: Since RadixAttention is now always enabled, we need to either:
# 1. Use the existing baseline_results.json (if it was run before RadixAttention)
# 2. Or disable RadixAttention temporarily for baseline
# 3. Or acknowledge that "baseline" is actually with RadixAttention enabled

echo "Note: RadixAttention is enabled by default in the current build."
echo "If you have baseline_results.json from before RadixAttention was added,"
echo "we'll use that. Otherwise, both runs will use RadixAttention."
echo ""

if [ -f "baseline_results.json" ]; then
    echo "✅ Found existing baseline_results.json"
    read -p "Use existing baseline results? (y/n, default: y): " USE_EXISTING
    USE_EXISTING=${USE_EXISTING:-y}
    
    if [ "$USE_EXISTING" != "y" ]; then
        echo "Running new baseline benchmark..."
        python3 run_baseline_benchmark.py --max-samples "$NUM_SAMPLES" --output baseline_results.json
    else
        echo "Using existing baseline_results.json"
    fi
else
    echo "No existing baseline found. Running baseline benchmark..."
    python3 run_baseline_benchmark.py --max-samples "$NUM_SAMPLES" --output baseline_results.json
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  STEP 2: Running RadixAttention Benchmark"
echo "═══════════════════════════════════════════════════════════════"
echo ""

echo "Running benchmark with RadixAttention enabled..."
python3 run_baseline_benchmark.py --max-samples "$NUM_SAMPLES" --output radixattention_results.json

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  STEP 3: Comparing Results"
echo "═══════════════════════════════════════════════════════════════"
echo ""

python3 compare_results.py baseline_results.json radixattention_results.json

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  Benchmark comparison complete!"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "Results saved to:"
echo "  • baseline_results.json"
echo "  • radixattention_results.json"
echo ""



