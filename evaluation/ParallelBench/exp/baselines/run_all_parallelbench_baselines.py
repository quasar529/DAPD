#!/usr/bin/env python3
"""Run Fast-dLLM, KLASS, or EB-Sampler on ParallelBench."""

import argparse
import csv
import fcntl
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

PARALLELBENCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PARALLELBENCH_ROOT))

from dataset.parallel_bench import ParallelBench, PARALLEL_BENCH_TASKS
from model import load_model

MODEL_NAME = "GSAI-ML/LLaDA-8B-Instruct"
NUM_SAMPLE_OUTPUTS = 5

GEN_LENGTH_MAP = {
    "waiting_line_n15": 128,
    "waiting_line": 32,
    "puzzle": 64,
    "paraphrase_summarize": 128,
    "words_to_sentence": 64,
}
DEFAULT_GEN_LENGTH = 64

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
    for prefix, length in GEN_LENGTH_MAP.items():
        if task.startswith(prefix):
            return length
    return DEFAULT_GEN_LENGTH


def get_baseline_config(args: argparse.Namespace, gen_length: int) -> Dict[str, Any]:
    baseline = args.baseline
    generation = {
        "max_tokens": gen_length,
        "steps": args.steps or gen_length,
        "block_length": args.block_length or gen_length,
        "temperature": args.temperature,
        "remasking": "low_confidence",
        "softmax_dtype": args.softmax_dtype,
        "confidence_eos_eot_inf": args.confidence_eos_eot_inf,
    }

    if baseline == "fast_dllm":
        generation.update(
            {
                "remasking": "low_confidence_threshold",
                "fast_dllm_threshold": args.threshold,
                "fast_dllm_use_cache": False,
                "fast_dllm_dual_cache": args.dual_cache,
            }
        )
    elif baseline == "klass":
        generation.update(
            {
                "klass_conf_threshold": args.conf_threshold,
                "klass_kl_threshold": args.kl_threshold,
                "klass_kl_history_length": args.kl_history_length,
                "klass_alg": args.klass_alg,
                "klass_unmask_strategy": args.unmask_strategy,
            }
        )
    elif baseline == "eb":
        generation.update({"eb_gamma": args.eb_gamma})
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")

    return {
        "method_name": baseline,
        "method_type": "baseline",
        "model": {
            "model_name": args.model_name,
            "accel_framework": None if baseline == "fast_dllm" else baseline,
        },
        "generation": generation,
    }


def results_paths(baseline: str, results_prefix: Optional[str] = None) -> Dict[str, Path]:
    results_dir = PARALLELBENCH_ROOT / "results" / "baselines" / baseline
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = results_prefix or f"{baseline}_parallelbench"
    return {
        "dir": results_dir,
        "json": results_dir / f"{prefix}_results.json",
        "csv": results_dir / f"{prefix}_results.csv",
        "lock": results_dir / f".{prefix}_lock",
    }


def load_results(paths: Dict[str, Path], args: argparse.Namespace) -> Dict[str, Any]:
    if paths["json"].exists():
        with open(paths["lock"], "a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            try:
                with open(paths["json"]) as f:
                    return json.load(f)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    return {
        "experiments": [],
        "summary": {"by_task_type": {}, "by_task": {}},
        "metadata": {
            "model": args.model_name,
            "baseline": args.baseline,
            "command": " ".join(sys.argv),
        },
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
    }


def update_summary(results: Dict[str, Any]) -> None:
    by_task_type = {}
    by_task = {}
    for exp in results["experiments"]:
        task_type = exp["task"].split("/")[0]
        by_task_type.setdefault(task_type, {"scores": [], "nfes": [], "count": 0})
        by_task_type[task_type]["scores"].append(exp["metrics"].get("score", 0))
        by_task_type[task_type]["nfes"].append(exp.get("avg_nfe", 0))
        by_task_type[task_type]["count"] += 1
        by_task[exp["task"]] = {
            "score": exp["metrics"].get("score", 0),
            "nfe": exp.get("avg_nfe", 0),
        }

    for task_type, stats in by_task_type.items():
        stats["avg_score"] = sum(stats["scores"]) / len(stats["scores"])
        stats["avg_nfe"] = sum(stats["nfes"]) / len(stats["nfes"])
        del stats["scores"]
        del stats["nfes"]

    results["summary"]["by_task_type"] = by_task_type
    results["summary"]["by_task"] = by_task


def save_results(paths: Dict[str, Path], results: Dict[str, Any]) -> None:
    results["updated_at"] = datetime.now().isoformat()
    update_summary(results)
    with open(paths["lock"], "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            with open(paths["json"], "w") as f:
                json.dump(results, f, indent=2, default=str)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def save_csv(paths: Dict[str, Path], result: Dict[str, Any]) -> None:
    columns = [
        "baseline",
        "task",
        "task_type",
        "score",
        "score_strict",
        "avg_nfe",
        "num_samples",
        "model",
        "config",
        "timestamp",
    ]
    row = {
        "baseline": result["method_name"],
        "task": result["task"],
        "task_type": result["task"].split("/")[0],
        "score": result["metrics"].get("score", 0),
        "score_strict": result["metrics"].get("score_strict", 0),
        "avg_nfe": result.get("avg_nfe", 0),
        "num_samples": result.get("num_samples", 0),
        "model": result.get("model", MODEL_NAME),
        "config": json.dumps(result["config"], sort_keys=True),
        "timestamp": result.get("timestamp", datetime.now().isoformat()),
    }

    with open(paths["lock"], "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            rows = []
            if paths["csv"].exists():
                with open(paths["csv"], newline="") as f:
                    rows = [r for r in csv.DictReader(f) if r.get("task") != row["task"]]
            rows.append(row)
            with open(paths["csv"], "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class BaselineParallelBenchRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.paths = results_paths(args.baseline, args.results_prefix)
        self.results = load_results(self.paths, args)
        self.model_cache: Dict[str, Any] = {}

    def get_model(self, model_config: Dict[str, Any]) -> Any:
        key = json.dumps(model_config, sort_keys=True)
        if key not in self.model_cache:
            if self.model_cache:
                self.model_cache.clear()
                torch.cuda.empty_cache()
            print(f"Loading model: {model_config}")
            self.model_cache[key] = load_model(**model_config)
        return self.model_cache[key]

    def run_task(self, task: str) -> Dict[str, Any]:
        gen_length = get_gen_length(task)
        config = get_baseline_config(self.args, gen_length)
        dataset = ParallelBench(task, num_samples=self.args.num_samples)
        model = self.get_model(config["model"])

        print(f"\n{'=' * 60}")
        print(f"Baseline: {self.args.baseline}")
        print(f"Task: {task}")
        print(f"Generation: {config['generation']}")
        print(f"{'=' * 60}")

        outputs, labels, nfes, sample_outputs = [], [], [], []
        for idx in tqdm(range(len(dataset)), desc=task):
            sample = dataset[idx]
            with torch.no_grad():
                output = model.generate(
                    **sample["input"],
                    gen_config=config["generation"],
                    output_history=False,
                )
            outputs.append(output.output)
            labels.append(sample["label"])
            nfes.append(output.nfe)
            if len(sample_outputs) < NUM_SAMPLE_OUTPUTS:
                sample_outputs.append(
                    {
                        "idx": idx,
                        "output": output.output[:200],
                        "nfe": output.nfe,
                    }
                )

        metrics = dataset.compute_metrics(outputs, labels)
        avg_nfe = sum(nfes) / len(nfes) if nfes else 0.0
        result = {
            "task": task,
            "method_name": config["method_name"],
            "method_type": config["method_type"],
            "model": self.args.model_name,
            "config": config["generation"],
            "metrics": metrics,
            "avg_nfe": avg_nfe,
            "num_samples": len(dataset),
            "timestamp": datetime.now().isoformat(),
            "sample_outputs": sample_outputs,
        }
        print(f"Score: {metrics.get('score', 0):.2f}%, NFE: {avg_nfe:.2f}")
        return result

    def save_result(self, result: Dict[str, Any]) -> None:
        self.results["experiments"] = [
            exp for exp in self.results["experiments"] if exp["task"] != result["task"]
        ]
        self.results["experiments"].append(result)
        save_results(self.paths, self.results)
        save_csv(self.paths, result)

    def run(self, tasks: List[str]) -> None:
        for task in tasks:
            result = self.run_task(task)
            self.save_result(result)
        print(f"\nResults: {self.paths['json']}")
        print(f"CSV: {self.paths['csv']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=["fast_dllm", "klass", "eb"], required=True)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--tasks", default=None, help="Comma-separated tasks, paper, or all")
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--results-prefix", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--block-length", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--softmax-dtype", default="float64")
    parser.add_argument("--confidence-eos-eot-inf", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--dual-cache", action="store_true")
    parser.add_argument("--conf-threshold", type=float, default=0.9)
    parser.add_argument("--kl-threshold", type=float, default=0.01)
    parser.add_argument("--kl-history-length", type=int, default=2)
    parser.add_argument("--klass-alg", default="klass")
    parser.add_argument("--unmask-strategy", default="all")
    parser.add_argument("--eb-gamma", type=float, default=0.1)
    return parser.parse_args()


def resolve_tasks(args: argparse.Namespace) -> List[str]:
    if args.tasks == "paper" or (args.tasks is None and args.task_type is None):
        return list(PAPER_PARALLELBENCH_TASKS)
    if args.tasks and args.tasks != "all":
        return [task.strip() for task in args.tasks.split(",") if task.strip()]
    if args.task_type:
        return [task for task in PARALLEL_BENCH_TASKS if task.startswith(args.task_type)]
    return list(PARALLEL_BENCH_TASKS)


def main() -> None:
    args = parse_args()
    tasks = resolve_tasks(args)
    print(f"Tasks ({len(tasks)}):")
    for task in tasks[:10]:
        print(f"  - {task}")
    if len(tasks) > 10:
        print(f"  ... and {len(tasks) - 10} more")
    BaselineParallelBenchRunner(args).run(tasks)


if __name__ == "__main__":
    main()
