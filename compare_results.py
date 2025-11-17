#!/usr/bin/env python3
"""
Compare baseline and RadixAttention benchmark results
"""

import json
import sys
import argparse

def load_results(filepath):
    """Load results from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def compare_results(baseline_file, radix_file):
    """Compare two result files"""
    
    baseline = load_results(baseline_file)
    radix = load_results(radix_file)
    
    print("="*80)
    print("PERFORMANCE COMPARISON: Baseline vs RadixAttention")
    print("="*80)
    
    # Basic statistics
    print("\n📊 Basic Statistics:")
    print(f"  Baseline - Processed: {baseline['processed_samples']}, Successful: {baseline['successful']}, Failed: {baseline['failed']}")
    print(f"  RadixAttention - Processed: {radix['processed_samples']}, Successful: {radix['successful']}, Failed: {radix['failed']}")
    
    # Metrics comparison
    print("\n⚡ Performance Metrics:")
    
    baseline_metrics = baseline.get('metrics', {})
    radix_metrics = radix.get('metrics', {})
    
    metrics = [
        ('Average First Token Time (s)', 'avg_first_token_time', 'lower'),
        ('Tokens per Second', 'tokens_per_second', 'higher'),
        ('Average Latency (s)', 'avg_latency', 'lower'),
        ('Throughput (samples/sec)', 'throughput_samples_per_sec', 'higher')
    ]
    
    for name, key, direction in metrics:
        baseline_val = baseline_metrics.get(key, 0)
        radix_val = radix_metrics.get(key, 0)
        
        if baseline_val == 0:
            improvement = 0
        else:
            if direction == 'higher':
                improvement = ((radix_val - baseline_val) / baseline_val) * 100
            else:
                improvement = ((baseline_val - radix_val) / baseline_val) * 100
        
        print(f"\n  {name}:")
        print(f"    Baseline:     {baseline_val:.4f}")
        print(f"    RadixAttention: {radix_val:.4f}")
        print(f"    Improvement:   {improvement:+.2f}%")
    
    # Memory usage (if available)
    if 'memory_usage' in baseline or 'memory_usage' in radix:
        print("\n💾 Memory Usage:")
        baseline_mem = baseline.get('memory_usage', 0)
        radix_mem = radix.get('memory_usage', 0)
        if baseline_mem > 0:
            mem_reduction = ((baseline_mem - radix_mem) / baseline_mem) * 100
            print(f"    Baseline:     {baseline_mem:.2f} MB")
            print(f"    RadixAttention: {radix_mem:.2f} MB")
            print(f"    Reduction:    {mem_reduction:+.2f}%")
    
    # Accuracy comparison (if available)
    if 'responses' in baseline and 'responses' in radix:
        print("\n🎯 Accuracy Analysis:")
        
        baseline_responses = baseline.get('responses', [])
        radix_responses = radix.get('responses', [])
        
        if baseline_responses and radix_responses:
            # Compare first token times
            baseline_ttft = [r.get('first_token_time', 0) for r in baseline_responses if r.get('first_token_time')]
            radix_ttft = [r.get('first_token_time', 0) for r in radix_responses if r.get('first_token_time')]
            
            if baseline_ttft and radix_ttft:
                avg_baseline_ttft = sum(baseline_ttft) / len(baseline_ttft)
                avg_radix_ttft = sum(radix_ttft) / len(radix_ttft)
                ttft_improvement = ((avg_baseline_ttft - avg_radix_ttft) / avg_baseline_ttft) * 100
                
                print(f"  Average TTFT Improvement: {ttft_improvement:+.2f}%")
                print(f"    Baseline:     {avg_baseline_ttft:.4f}s")
                print(f"    RadixAttention: {avg_radix_ttft:.4f}s")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    if radix_metrics.get('tokens_per_second', 0) > baseline_metrics.get('tokens_per_second', 0):
        print("✅ RadixAttention shows improved performance!")
    else:
        print("⚠️  RadixAttention performance needs optimization")
    
    print("\nKey Improvements:")
    for name, key, direction in metrics:
        baseline_val = baseline_metrics.get(key, 0)
        radix_val = radix_metrics.get(key, 0)
        
        if baseline_val > 0:
            if direction == 'higher':
                improvement = ((radix_val - baseline_val) / baseline_val) * 100
            else:
                improvement = ((baseline_val - radix_val) / baseline_val) * 100
            
            if improvement > 0:
                print(f"  • {name}: {improvement:+.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare benchmark results")
    parser.add_argument("baseline_file", help="Baseline results JSON file")
    parser.add_argument("radix_file", help="RadixAttention results JSON file")
    
    args = parser.parse_args()
    
    try:
        compare_results(args.baseline_file, args.radix_file)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)



