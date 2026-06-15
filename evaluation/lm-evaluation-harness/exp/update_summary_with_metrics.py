#!/usr/bin/env python3
"""
Update summary.csv with evaluation metrics from lm-eval output JSON files.
Usage: python update_summary_with_metrics.py <results_json_path> <summary_csv_path> <task_name>
"""

import json
import csv
import sys
import os
from datetime import datetime
from pathlib import Path


def extract_main_metric(results, task_name):
    """Extract the main metric for a given task."""
    if task_name not in results.get('results', {}):
        return None, None
    
    task_results = results['results'][task_name]
    
    # Define primary metrics for each task type
    metric_mapping = {
        'humaneval': ['pass@1', 'pass_at_1'],
        'humaneval_instruct': ['pass@1', 'pass_at_1'],  # Added for humaneval_instruct
        'mbpp': ['pass@1', 'pass_at_1'],
        'gsm8k': ['exact_match,flexible-extract'],
        'math500': ['exact_match'],
        'math': ['exact_match'],
        'minerva_math500': ['exact_match'],
        'ifeval': ['inst_level_loose_acc', 'prompt_level_loose_acc', 'inst_level_strict_acc', 'prompt_level_strict_acc'],
        # JSONSchema Bench - return both metrics
        'jsonschema_bench_easy': ['json_validity', 'schema_compliance'],
        'jsonschema_bench_medium': ['json_validity', 'schema_compliance'],
        'jsonschema_bench_hard': ['json_validity', 'schema_compliance'],
        'jsonschema_bench': ['json_validity', 'schema_compliance'],
    }
    
    # Get the primary metric name(s) for this task
    primary_metrics = metric_mapping.get(task_name.lower())
    
    if not primary_metrics:
        # Try common metrics
        for metric in ['pass@1', 'pass_at_1', 'exact_match', 'acc', 'accuracy']:
            for key in task_results:
                if metric in key.lower() and 'stderr' not in key:
                    return metric, task_results[key]
        
        # Return first available metric
        for key, value in task_results.items():
            if 'stderr' not in key and 'alias' not in key and 'samples' not in key:
                return key.split(',')[0], value
        return None, None
    
    # Look for the metric in results
    # First try exact key lookup (e.g., 'exact_match,flexible-extract' for gsm8k)
    for primary_metric in primary_metrics:
        if primary_metric in task_results:
            # Return the metric name without filter suffix for display
            metric_name = primary_metric.split(',')[0]
            return metric_name, task_results[primary_metric]
    
    # Fallback: try startswith matching with ,none suffix
    for primary_metric in primary_metrics:
        key_with_none = f"{primary_metric},none"
        if key_with_none in task_results:
            return primary_metric, task_results[key_with_none]
    
    # Fallback: try startswith matching for other cases
    for primary_metric in primary_metrics:
        for key in task_results:
            if key.startswith(primary_metric) and 'stderr' not in key:
                metric_name = primary_metric.split(',')[0]
                return metric_name, task_results[key]
    
    return primary_metrics[0].split(',')[0], None


def extract_all_metrics(results, task_name):
    """Extract all relevant metrics for a given task (for tasks with multiple metrics like jsonschema_bench)."""
    if task_name not in results.get('results', {}):
        return {}
    
    task_results = results['results'][task_name]
    
    # Tasks that need multiple metrics
    multi_metric_tasks = {
        'jsonschema_bench_easy': ['json_validity', 'schema_compliance'],
        'jsonschema_bench_medium': ['json_validity', 'schema_compliance'],
        'jsonschema_bench_hard': ['json_validity', 'schema_compliance'],
        'jsonschema_bench': ['json_validity', 'schema_compliance'],
    }
    
    if task_name.lower() in multi_metric_tasks:
        metrics_to_find = multi_metric_tasks[task_name.lower()]
        found_metrics = {}
        for metric in metrics_to_find:
            # Try exact match first
            if metric in task_results:
                found_metrics[metric] = task_results[metric]
            # Try with ,none suffix
            elif f"{metric},none" in task_results:
                found_metrics[metric] = task_results[f"{metric},none"]
        return found_metrics
    
    # For single metric tasks, return just the main metric
    metric_name, metric_value = extract_main_metric(results, task_name)
    if metric_name and metric_value is not None:
        return {metric_name: metric_value}
    return {}


def update_summary_csv(results_json_path, summary_csv_path, task_name):
    """Update the last row of summary.csv with metrics from results JSON."""
    
    # Read the results JSON
    try:
        with open(results_json_path, 'r') as f:
            results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"❌ Error reading results JSON: {e}")
        return False
    
    # Extract all metrics (supports multiple metrics for jsonschema_bench)
    all_metrics = extract_all_metrics(results, task_name)
    
    if not all_metrics:
        print(f"⚠️  Could not find metrics for task '{task_name}' in results")
        print(f"Available results: {list(results.get('results', {}).keys())}")
        return False
    
    # Check if summary CSV exists
    if not os.path.exists(summary_csv_path):
        print(f"❌ Summary CSV not found: {summary_csv_path}")
        return False
    
    # Read all rows from CSV
    rows = []
    header = None
    with open(summary_csv_path, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    
    if not rows:
        print(f"❌ No data rows in summary CSV")
        return False
    
    # For jsonschema_bench, we record both json_validity and schema_compliance
    # Check if these columns exist, if not add them
    json_validity_col = 'json_validity'
    schema_compliance_col = 'schema_compliance'
    metric_col = 'metric_name'
    value_col = 'metric_value'
    
    # Add jsonschema columns if needed and task is jsonschema_bench
    if 'jsonschema_bench' in task_name.lower():
        if json_validity_col not in header:
            header.append(json_validity_col)
        if schema_compliance_col not in header:
            header.append(schema_compliance_col)
        
        # Ensure all existing rows have correct length
        for row in rows:
            while len(row) < len(header):
                row.append('')
        
        # Update the last row with both metrics
        last_row = rows[-1]
        while len(last_row) < len(header):
            last_row.append('')
        
        if json_validity_col in header and 'json_validity' in all_metrics:
            idx = header.index(json_validity_col)
            val = all_metrics['json_validity']
            last_row[idx] = round(val, 4) if isinstance(val, float) else val
        
        if schema_compliance_col in header and 'schema_compliance' in all_metrics:
            idx = header.index(schema_compliance_col)
            val = all_metrics['schema_compliance']
            last_row[idx] = round(val, 4) if isinstance(val, float) else val
        
        # Also set metric_name and metric_value for backward compatibility
        if metric_col in header:
            last_row[header.index(metric_col)] = 'json_validity,schema_compliance'
        if value_col in header:
            jv = all_metrics.get('json_validity', 0)
            sc = all_metrics.get('schema_compliance', 0)
            last_row[header.index(value_col)] = f"{jv:.4f},{sc:.4f}"
        
        print(f"✅ Updated summary CSV with json_validity={all_metrics.get('json_validity', 0):.4f}, schema_compliance={all_metrics.get('schema_compliance', 0):.4f}")
    else:
        # Original single-metric behavior
        if metric_col not in header or value_col not in header:
            print(f"⚠️  Warning: metric columns not found in CSV header")
            print(f"   Expected columns: {metric_col}, {value_col}")
            print(f"   Found columns: {header}")
            print(f"   Adding metric columns...")
            
            if metric_col not in header:
                header.append(metric_col)
            if value_col not in header:
                header.append(value_col)
            
            for row in rows:
                while len(row) < len(header):
                    row.append('')
        
        last_row = rows[-1]
        metric_idx = header.index(metric_col)
        value_idx = header.index(value_col)
        
        while len(last_row) < len(header):
            last_row.append('')
        
        # Use first metric from all_metrics
        metric_name = list(all_metrics.keys())[0]
        metric_value = all_metrics[metric_name]
        
        last_row[metric_idx] = metric_name
        last_row[value_idx] = round(metric_value, 4) if isinstance(metric_value, float) else metric_value
        
        print(f"✅ Updated summary CSV with {metric_name}={metric_value:.4f}")
    
    # Write back to CSV
    with open(summary_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    
    return True


def main():
    if len(sys.argv) != 4:
        print("Usage: python update_summary_with_metrics.py <results_json_path> <summary_csv_path> <task_name>")
        sys.exit(1)
    
    results_json_path = sys.argv[1]
    summary_csv_path = sys.argv[2]
    task_name = sys.argv[3]
    
    success = update_summary_csv(results_json_path, summary_csv_path, task_name)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
