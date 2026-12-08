"""CLI runner for the Unified 5-Tool RCA Evaluation Harness across OpenRCA, RCAEval, and OpenRCA 2.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rca_eval.adapters import OpenRCA2Adapter, OpenRCAAdapter, RCAEvalAdapter
from rca_eval.agents import EviRCABaseline, OpenAICompatClient, OpenRCAAgentBaseline, PiRCAAgent, UnifiedReActAgent
from rca_eval.evaluators import evaluate_openrca_dataset, evaluate_rcaeval_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified 5-tool RCA evaluation harness.")
    parser.add_argument("--benchmark", required=True, choices=["openrca", "rcaeval", "openrca2"])
    parser.add_argument("--data-root", required=True, help="Path to benchmark dataset root directory.")
    parser.add_argument("--system", default="Market/cloudbed-1", help="Sub-system for OpenRCA (e.g. Market/cloudbed-1, Bank, Telecom).")
    parser.add_argument("--agent", default="react", choices=["react", "openrca_baseline", "evirca", "pi"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-14B-AWQ")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Optional case limit (e.g. 10 for smoke test).")
    parser.add_argument("--out-dir", default="results/eval_run")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if args.benchmark == "openrca":
        adapter = OpenRCAAdapter(data_root, system=args.system)
    elif args.benchmark == "rcaeval":
        adapter = RCAEvalAdapter(data_root, datasets=["RE2-SS", "RE2-TT"], exclude_datasets=["RE2-OB"])
    else:
        adapter = OpenRCA2Adapter(data_root)

    cases = adapter.list_cases()
    if args.limit > 0:
        cases = cases[: args.limit]

    if args.agent == "pi":
        agent = PiRCAAgent(
            base_url=args.base_url,
            model_name=args.model,
            max_steps=args.max_steps,
            temperature=args.temperature,
            enable_thinking=False,
        )
    else:
        llm = OpenAICompatClient(model=args.model, base_url=args.base_url, enable_thinking=False)
        if args.agent == "react":
            agent = UnifiedReActAgent(llm, max_steps=args.max_steps, temperature=args.temperature)
        elif args.agent == "openrca_baseline":
            agent = OpenRCAAgentBaseline(llm, temperature=args.temperature)
        else:
            agent = EviRCABaseline(llm, temperature=args.temperature)

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_predictions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    traj_path = raw_dir / "trajectories.jsonl"

    trajectories = []
    with traj_path.open("w", encoding="utf-8") as fh:
        for idx, case in enumerate(cases, 1):
            traj = agent.run_case(adapter, case, seed=args.seed)
            trajectories.append(traj)
            fh.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{idx}/{len(cases)}] {case.case_id} ({traj.elapsed_seconds:.1f}s)", flush=True)

    if args.benchmark == "openrca":
        res = evaluate_openrca_dataset(
            [t.decision_output.formatted_prediction for t in trajectories],
            [c.scoring_points or "" for c in cases],
            [c.task_index or "" for c in cases],
        )
        summary = res.to_dict()
    else:
        res = evaluate_rcaeval_dataset(
            [t.decision_output.ranked_components for t in trajectories],
            [c.ground_truth[0].component if c.ground_truth else "" for c in cases],
        )
        summary = res.to_dict()

    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)
    print("Summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
