#!/usr/bin/env python3
"""
DAPD Full ParallelBench Experiment Runner

Runs paper DAPD on ALL ParallelBench datasets:
- waiting_line (10 tasks)
- waiting_line_n15 (10 tasks)
- puzzle (2 tasks)
- paraphrase_summarize (2 tasks)
- words_to_sentence (6 tasks)
"""

import argparse
import csv
import fcntl
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
from tqdm import tqdm

PARALLELBENCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PARALLELBENCH_ROOT))

from dataset.parallel_bench import ParallelBench, PARALLEL_BENCH_TASKS
from model.dapd_model import DapdModel

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# ============================================================
# DEFAULTS
# ============================================================

MODEL_NAME = "GSAI-ML/LLaDA-8B-Instruct"
RESULTS_FILE_PREFIX = "dapd_all_parallelbench"
DEFAULT_DAPD_ALG = "dapd_staged"
DEFAULT_TAU_MIN = 0.01
DEFAULT_TAU_MAX = 0.15

# Generation length by task type
GEN_LENGTH_MAP = {
    "waiting_line_n15": 128,
    "waiting_line": 32,
    "puzzle": 64,
    "paraphrase_summarize": 128,
    "words_to_sentence": 64,
}

DEFAULT_GEN_LENGTH = 64
NUM_SAMPLE_OUTPUTS = 5

PAPER_PARALLELBENCH_TASKS = [
    "waiting_line_n15/copy",
    "waiting_line_n15/insert_index",
    "waiting_line_n15/insert_random",
    "waiting_line_n15/remove_index",
    "waiting_line_n15/remove_random",
    "waiting_line_n15/replace_index",
    "waiting_line_n15/replace_random",
    "waiting_line_n15/reverse",
    "waiting_line_n15/shuffle",
    "waiting_line_n15/sort",
    "puzzle/latin_square_n4",
    "puzzle/sudoku_n4_12",
    "paraphrase_summarize/chatgpt-paraphrases",
    "paraphrase_summarize/samsum",
    "words_to_sentence/easy",
    "words_to_sentence/easy_n1",
    "words_to_sentence/easy_n3",
    "words_to_sentence/easy_n4",
    "words_to_sentence/easy_n5",
    "words_to_sentence/easy_n6",
]


def get_gen_length(task: str) -> int:
    """Get appropriate gen_length based on task type."""
    for prefix, length in GEN_LENGTH_MAP.items():
        if task.startswith(prefix):
            return length
    return DEFAULT_GEN_LENGTH


def get_dapd_config(
    gen_length: int,
    *,
    alg: str = DEFAULT_DAPD_ALG,
    tau_min: float = DEFAULT_TAU_MIN,
    tau_max: float = DEFAULT_TAU_MAX,
) -> Dict:
    """Build DAPD generation settings for a run."""
    return {
        "method_name": f"dapd_{alg}",
        "method_type": "dapd",
        "model": {
            "model_name": MODEL_NAME,
        },
        "generation": {
            "gen_length": gen_length,
            "layer_ratio": 0.3,
            "tau_min": tau_min,
            "tau_max": tau_max,
            "alg": alg,
        },
    }


RESULTS_DIR = PARALLELBENCH_ROOT / "results"
RESULTS_FILE = RESULTS_DIR / f"{RESULTS_FILE_PREFIX}_results.json"
CSV_FILE = RESULTS_DIR / f"{RESULTS_FILE_PREFIX}_results.csv"
LOCK_FILE = RESULTS_DIR / f".{RESULTS_FILE_PREFIX}_lock"


def set_results_file_prefix(prefix: str) -> None:
    """Route each reproducibility run to an isolated result file."""
    global RESULTS_FILE_PREFIX, RESULTS_FILE, CSV_FILE, LOCK_FILE
    RESULTS_FILE_PREFIX = prefix
    RESULTS_FILE = RESULTS_DIR / f"{RESULTS_FILE_PREFIX}_results.json"
    CSV_FILE = RESULTS_DIR / f"{RESULTS_FILE_PREFIX}_results.csv"
    LOCK_FILE = RESULTS_DIR / f".{RESULTS_FILE_PREFIX}_lock"


def load_results() -> Dict:
    """Load existing results or create new."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    if RESULTS_FILE.exists():
        lock_file = open(LOCK_FILE, 'w')
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            with open(RESULTS_FILE) as f:
                data = json.load(f)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()
        return data
    
    return {
        "experiments": [],
        "summary": {"by_task_type": {}, "by_task": {}},
        "metadata": {
            "model": MODEL_NAME,
            "method": DEFAULT_DAPD_ALG,
            "tau_min": DEFAULT_TAU_MIN,
            "tau_max": DEFAULT_TAU_MAX,
            "alg": DEFAULT_DAPD_ALG,
        },
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
    }


def update_summary_stats(results: Dict) -> None:
    """Update summary statistics."""
    experiments = results["experiments"]
    
    # Group by task type
    by_task_type = {}
    for exp in experiments:
        task = exp["task"]
        task_type = task.split("/")[0]
        if task_type not in by_task_type:
            by_task_type[task_type] = {"scores": [], "nfes": [], "count": 0}
        by_task_type[task_type]["scores"].append(exp["metrics"].get("score", 0))
        by_task_type[task_type]["nfes"].append(exp.get("avg_nfe", 0))
        by_task_type[task_type]["count"] += 1
    
    for task_type, stats in by_task_type.items():
        by_task_type[task_type] = {
            "avg_score": sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0,
            "avg_nfe": sum(stats["nfes"]) / len(stats["nfes"]) if stats["nfes"] else 0,
            "count": stats["count"],
        }
    
    # By task
    by_task = {}
    for exp in experiments:
        task = exp["task"]
        by_task[task] = {
            "score": exp["metrics"].get("score", 0),
            "nfe": exp.get("avg_nfe", 0),
        }
    
    results["summary"]["by_task_type"] = by_task_type
    results["summary"]["by_task"] = by_task


def save_results(results: Dict) -> None:
    """Save results with file locking."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results["updated_at"] = datetime.now().isoformat()
    update_summary_stats(results)
    
    lock_file = open(LOCK_FILE, 'w')
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        with open(RESULTS_FILE, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()
    
    print(f"Results saved to {RESULTS_FILE}")


def save_to_csv(result: Dict) -> None:
    """Append result to CSV file with file locking."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # CSV columns
    csv_columns = [
        "task", "task_type", "score", "score_strict", "avg_nfe", "num_samples",
        "tau_min", "tau_max", "alg",
        "model", "timestamp"
    ]
    
    # Prepare row data
    task_type = result["task"].split("/")[0] if "/" in result["task"] else result["task"]
    row = {
        "task": result["task"],
        "task_type": task_type,
        "score": result["metrics"].get("score", 0),
        "score_strict": result["metrics"].get("score_strict", 0),
        "avg_nfe": result.get("avg_nfe", 0),
        "num_samples": result.get("num_samples", 0),
        "tau_min": result["config"].get("tau_min", 0),
        "tau_max": result["config"].get("tau_max", 0),
        "alg": result["config"].get("alg", DEFAULT_DAPD_ALG),
        "model": result.get("model", MODEL_NAME),
        "timestamp": result.get("timestamp", datetime.now().isoformat()),
    }
    
    lock_file = open(LOCK_FILE, 'w')
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        
        # Check if file exists and read existing data
        existing_rows = []
        write_header = True
        if CSV_FILE.exists():
            with open(CSV_FILE, 'r', newline='') as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)
            write_header = False
            # Remove existing row for this task if exists
            existing_rows = [r for r in existing_rows if r.get("task") != result["task"]]
        
        # Add new row
        existing_rows.append(row)
        
        # Write all rows
        with open(CSV_FILE, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns)
            writer.writeheader()
            writer.writerows(existing_rows)
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()
    
    print(f"CSV updated: {CSV_FILE}")


def add_experiment_result(results: Dict, experiment: Dict) -> None:
    """Add a single experiment result and save."""
    existing_idx = None
    for idx, exp in enumerate(results["experiments"]):
        if exp["task"] == experiment["task"]:
            existing_idx = idx
            break
    
    if existing_idx is not None:
        results["experiments"][existing_idx] = experiment
    else:
        results["experiments"].append(experiment)
    
    save_results(results)
    save_to_csv(experiment)  # Also save to CSV


class AllParallelBenchExperiment:
    """Run DAPD experiments on all ParallelBench tasks."""
    
    def __init__(
        self,
        use_wandb: bool = True,
        num_samples: Optional[int] = None,
        alg: str = DEFAULT_DAPD_ALG,
        tau_min: float = DEFAULT_TAU_MIN,
        tau_max: float = DEFAULT_TAU_MAX,
    ):
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.num_samples = num_samples
        self.alg = alg
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.model_cache = {}
        self.results = load_results()
        self.results["metadata"].update({
            "method": self.alg,
            "tau_min": self.tau_min,
            "tau_max": self.tau_max,
            "alg": self.alg,
        })
        
    def _get_model(self, model_config: Dict) -> Any:
        """Get or create model (with caching)."""
        cache_key = model_config.get("model_name", "default")
        
        if cache_key not in self.model_cache:
            print(f"Loading model: {cache_key}")
            if self.model_cache:
                import gc
                for old_key in list(self.model_cache.keys()):
                    del self.model_cache[old_key]
                gc.collect()
                torch.cuda.empty_cache()
            
            self.model_cache[cache_key] = DapdModel(**model_config)
        
        return self.model_cache[cache_key]
    
    def run_single_experiment(self, task: str, config: Dict) -> Dict:
        """Run a single experiment."""
        print(f"\n{'='*60}")
        print(f"Task: {task}")
        print(f"Method: {config['generation'].get('alg', self.alg)}")
        print(f"tau_min={config['generation']['tau_min']}, tau_max={config['generation']['tau_max']}")
        print(f"gen_length={config['generation']['gen_length']}")
        print(f"{'='*60}")
        
        dataset = ParallelBench(task, num_samples=self.num_samples)
        model = self._get_model(config["model"])
        
        outputs = []
        labels = []
        nfes = []
        sample_outputs = []
        
        for i in tqdm(range(len(dataset)), desc=f"{task}"):
            sample = dataset[i]
            
            with torch.no_grad():
                output = model.generate(
                    **sample["input"],
                    gen_config=config["generation"],
                    output_history=True
                )
            
            outputs.append(output.output)
            labels.append(sample["label"])
            nfes.append(output.nfe)
            
            if len(sample_outputs) < NUM_SAMPLE_OUTPUTS:
                messages = sample["input"].get("messages", [])
                user_messages = [m for m in messages if m.get("role") == "user"]
                question = user_messages[-1]["content"] if user_messages else ""
                
                sample_outputs.append({
                    "idx": i,
                    "question": question[:300],
                    "output": output.output[:200],
                    "nfe": output.nfe,
                })
        
        metrics = dataset.compute_metrics(outputs, labels)
        avg_nfe = sum(nfes) / len(nfes) if nfes else 0
        
        result = {
            "task": task,
            "method_name": config["method_name"],
            "method_type": config["method_type"],
            "model": MODEL_NAME,
            "config": config["generation"],
            "metrics": metrics,
            "avg_nfe": avg_nfe,
            "num_samples": len(dataset),
            "timestamp": datetime.now().isoformat(),
            "sample_outputs": sample_outputs,
        }
        
        print(f"Score: {metrics.get('score', 'N/A'):.2f}%, NFE: {avg_nfe:.1f}")
        
        return result
    
    def log_to_wandb(self, result: Dict) -> None:
        """Log result to WandB."""
        if not self.use_wandb:
            return
        
        wandb.log({
            "task": result["task"],
            "score": result["metrics"].get("score", 0),
            "nfe": result["avg_nfe"],
            "tau_min": result["config"]["tau_min"],
            "tau_max": result["config"]["tau_max"],
        })
    
    def run_experiments(self, tasks: List[str]) -> None:
        """Run experiments for given tasks."""
        total_experiments = len(tasks)
        print(f"\nRunning {total_experiments} experiments")
        print(f"Model: {MODEL_NAME}")
        print(
            f"Method: {self.alg} "
            f"(tau_min={self.tau_min}, tau_max={self.tau_max}, alg={self.alg})"
        )
        
        if self.use_wandb:
            wandb.init(
                project="parallelbench-dapd",
                entity="quasar_yonsei-yonsei-university",
                name=f"dapd_all_tasks_{datetime.now().strftime('%m%d_%H%M')}",
                config={
                    "model": MODEL_NAME,
                    "tau_min": self.tau_min,
                    "tau_max": self.tau_max,
                    "alg": self.alg,
                    "num_tasks": len(tasks),
                },
                tags=["parallelbench", "dapd", self.alg],
            )
        
        completed = 0
        for task in tasks:
            try:
                gen_length = get_gen_length(task)
                config = get_dapd_config(
                    gen_length,
                    alg=self.alg,
                    tau_min=self.tau_min,
                    tau_max=self.tau_max,
                )
                
                result = self.run_single_experiment(task, config)
                add_experiment_result(self.results, result)
                self.log_to_wandb(result)
                completed += 1
                print(f"Progress: {completed}/{total_experiments}")
            except Exception as e:
                print(f"Error in {task}: {e}")
                import traceback
                traceback.print_exc()
        
        if self.use_wandb:
            wandb.finish()
        
        print(f"\nExperiments completed! ({completed}/{total_experiments} tasks)")
        print(f"Results saved to: {RESULTS_FILE}")
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY BY TASK TYPE")
        print("="*60)
        for task_type, stats in self.results["summary"]["by_task_type"].items():
            print(f"{task_type}: Score={stats['avg_score']:.2f}%, NFE={stats['avg_nfe']:.1f} ({stats['count']} tasks)")


def main():
    parser = argparse.ArgumentParser(description="Run DAPD on all ParallelBench tasks")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--num-samples", type=int, default=None, help="Limit samples per task")
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated task list. Defaults to the paper ParallelBench subset; use 'all' for every local task.",
    )
    parser.add_argument("--alg", default=DEFAULT_DAPD_ALG, choices=["dapd_staged", "dapd_direct"])
    parser.add_argument("--tau-min", type=float, default=DEFAULT_TAU_MIN)
    parser.add_argument("--tau-max", type=float, default=DEFAULT_TAU_MAX)
    parser.add_argument("--results-prefix", default=RESULTS_FILE_PREFIX)
    parser.add_argument("--task-type", type=str, default=None, 
                        help="Filter by task type (waiting_line, puzzle, etc.)")
    args = parser.parse_args()

    set_results_file_prefix(args.results_prefix)
    
    runner = AllParallelBenchExperiment(
        use_wandb=not args.no_wandb,
        num_samples=args.num_samples,
        alg=args.alg,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
    )
    
    # Determine which tasks to run
    if args.tasks:
        task_spec = args.tasks.strip().lower()
        if task_spec == "paper":
            tasks_to_run = PAPER_PARALLELBENCH_TASKS
        elif task_spec == "all":
            tasks_to_run = PARALLEL_BENCH_TASKS
        else:
            tasks_to_run = [t.strip() for t in args.tasks.split(",")]
    elif args.task_type:
        tasks_to_run = [t for t in PARALLEL_BENCH_TASKS if t.startswith(args.task_type)]
    else:
        tasks_to_run = PAPER_PARALLELBENCH_TASKS
    
    print(f"Tasks to run ({len(tasks_to_run)}):")
    for t in tasks_to_run[:10]:
        print(f"  - {t}")
    if len(tasks_to_run) > 10:
        print(f"  ... and {len(tasks_to_run) - 10} more")
    
    runner.run_experiments(tasks_to_run)


if __name__ == "__main__":
    main()
