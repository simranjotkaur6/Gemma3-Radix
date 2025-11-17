#!/usr/bin/env python3
"""
Run baseline benchmark on llama.cpp server with Gemma 3 model
"""

import json
import time
import requests
import base64
import os
import sys
from pathlib import Path
from datasets import load_from_disk

def encode_image(image_path):
    """Encode image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def run_benchmark(server_url="http://localhost:8080", dataset_dir="benchmark_data", max_samples=None):
    """Run benchmark on the server"""
    
    # Load dataset
    if not os.path.exists(dataset_dir):
        print(f"Dataset directory {dataset_dir} not found. Please run download_benchmark.sh first.")
        sys.exit(1)
    
    dataset = load_from_disk(dataset_dir)
    
    results = {
        "total_samples": len(dataset),
        "processed_samples": 0,
        "successful": 0,
        "failed": 0,
        "total_time": 0,
        "total_tokens": 0,
        "first_token_times": [],
        "responses": []
    }
    
    print(f"Starting benchmark with {len(dataset)} samples...")
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Limiting to {max_samples} samples")
    
    for idx, sample in enumerate(dataset):
        try:
            print(f"\nProcessing sample {idx + 1}/{len(dataset)}")
            
            # Prepare the request
            messages = []
            
            # Add image if available
            if "image" in sample and sample["image"] is not None:
                # Save image temporarily
                image_path = f"/tmp/benchmark_image_{idx}.png"
                sample["image"].save(image_path)
                
                image_base64 = encode_image(image_path)
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                        {"type": "text", "text": sample.get("conversations", [{}])[0].get("value", sample.get("question", ""))}
                    ]
                })
            else:
                # Text only
                prompt = sample.get("conversations", [{}])[0].get("value", sample.get("question", ""))
                messages.append({"role": "user", "content": prompt})
            
            # Make request
            start_time = time.time()
            response = requests.post(
                f"{server_url}/v1/chat/completions",
                json={
                    "model": "gemma-3-12b",
                    "messages": messages,
                    "temperature": 0.7,
                    "max_tokens": 512
                },
                timeout=120
            )
            
            first_token_time = None
            if response.status_code == 200:
                result = response.json()
                first_token_time = time.time() - start_time
                
                # Extract response
                if "choices" in result and len(result["choices"]) > 0:
                    content = result["choices"][0].get("message", {}).get("content", "")
                    finish_reason = result["choices"][0].get("finish_reason", "")
                    
                    # Get token counts if available
                    usage = result.get("usage", {})
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)
                    
                    results["total_tokens"] += completion_tokens
                    results["first_token_times"].append(first_token_time)
                    
                    results["responses"].append({
                        "sample_id": idx,
                        "prompt": sample.get("conversations", [{}])[0].get("value", sample.get("question", "")),
                        "response": content,
                        "expected": sample.get("conversations", [{}])[-1].get("value", "") if len(sample.get("conversations", [])) > 1 else "",
                        "first_token_time": first_token_time,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "finish_reason": finish_reason
                    })
                    
                    results["successful"] += 1
                    print(f"  ✓ Success (first token: {first_token_time:.2f}s, tokens: {completion_tokens})")
                else:
                    results["failed"] += 1
                    print(f"  ✗ No choices in response")
            else:
                results["failed"] += 1
                print(f"  ✗ Error: {response.status_code} - {response.text[:100]}")
            
            total_time = time.time() - start_time
            results["total_time"] += total_time
            results["processed_samples"] += 1
            
            # Clean up temp image
            if "image" in sample and sample["image"] is not None:
                try:
                    os.remove(f"/tmp/benchmark_image_{idx}.png")
                except:
                    pass
            
        except Exception as e:
            results["failed"] += 1
            results["processed_samples"] += 1
            print(f"  ✗ Exception: {str(e)}")
    
    # Calculate metrics
    if results["successful"] > 0:
        avg_first_token = sum(results["first_token_times"]) / len(results["first_token_times"])
        tokens_per_sec = results["total_tokens"] / results["total_time"] if results["total_time"] > 0 else 0
        avg_latency = results["total_time"] / results["processed_samples"]
    else:
        avg_first_token = 0
        tokens_per_sec = 0
        avg_latency = 0
    
    results["metrics"] = {
        "avg_first_token_time": avg_first_token,
        "tokens_per_second": tokens_per_sec,
        "avg_latency": avg_latency,
        "throughput_samples_per_sec": results["processed_samples"] / results["total_time"] if results["total_time"] > 0 else 0
    }
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run baseline benchmark")
    parser.add_argument("--server-url", default="http://localhost:8080", help="Server URL")
    parser.add_argument("--dataset-dir", default="benchmark_data", help="Dataset directory")
    parser.add_argument("--max-samples", type=int, help="Maximum number of samples to process")
    parser.add_argument("--output", default="baseline_results.json", help="Output file")
    
    args = parser.parse_args()
    
    results = run_benchmark(args.server_url, args.dataset_dir, args.max_samples)
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    print(f"Total samples: {results['total_samples']}")
    print(f"Processed: {results['processed_samples']}")
    print(f"Successful: {results['successful']}")
    print(f"Failed: {results['failed']}")
    print(f"\nMetrics:")
    print(f"  Average first token time: {results['metrics']['avg_first_token_time']:.3f}s")
    print(f"  Tokens per second: {results['metrics']['tokens_per_second']:.2f}")
    print(f"  Average latency: {results['metrics']['avg_latency']:.3f}s")
    print(f"  Throughput: {results['metrics']['throughput_samples_per_sec']:.3f} samples/sec")
    print(f"\nResults saved to {args.output}")



