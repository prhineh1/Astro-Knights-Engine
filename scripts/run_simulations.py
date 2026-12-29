#!/usr/bin/env python3
"""Batch runner to stress-test the Astro Knights engine with baseline agents."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astro_knights_engine.agents import HeuristicAgent, RandomAgent
from astro_knights_engine.simulation import GameResult, SimulationSummary, run_batch, run_game, summarize_results


def _print_summary(summary: SimulationSummary, elapsed_seconds: float) -> None:
    print(f"=== Agent: {summary.agent_name} ===")
    print(f"  Games:          {summary.num_games} (seeds {summary.start_seed}..{summary.start_seed + summary.num_games - 1})")
    print(f"  Wins:           {summary.wins} ({summary.win_rate * 100:.2f}%)")
    if summary.defeats_by_outcome:
        defeats_str = ", ".join(f"{k}={v}" for k, v in summary.defeats_by_outcome.items())
        print(f"  Defeats:        {defeats_str}")
    else:
        print("  Defeats:        none")
    print(f"  Turns:          avg={summary.avg_turns:.2f} (min={summary.min_turns}, max={summary.max_turns})")
    print(f"  Avg steps/game: {summary.avg_steps:.2f}")
    print(f"  Exceptions:     {summary.exceptions}")
    print(f"  Stalled games:  {summary.stalled_games}")
    print(f"  Elapsed:        {elapsed_seconds:.2f}s")
    if summary.failure_details:
        print("  Failures (first 10):")
        for detail in summary.failure_details[:10]:
            print(f"    - seed={detail['seed']}: {detail['error']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batched Astro Knights simulations.")
    parser.add_argument(
        "--agent",
        choices=("random", "heuristic", "both"),
        default="both",
        help="Which agent(s) to evaluate (default: both).",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="Number of consecutive seeded games per agent (default: 1000).",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="Starting random seed (default: 0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum actions per game before flagging as stalled (default: 1000).",
    )
    parser.add_argument(
        "--verify-round-trip",
        action="store_true",
        help="Verify full JSON round-trip after every action (slower).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes to use (default: 1).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write summary statistics as JSON.",
    )
    return parser.parse_args(argv)


def _run_one_worker(task: tuple[str, int, int, bool]) -> GameResult:
    agent_name, seed, max_steps, verify_round_trip = task
    agent = RandomAgent(seed=100_000 + seed) if agent_name == "random" else HeuristicAgent()
    return run_game(
        seed,
        agent,
        max_steps=max_steps,
        verify_invariants=True,
        verify_round_trip=verify_round_trip,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.games < 1:
        raise SystemExit("--games must be >= 1")
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be >= 1")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
    agent_names = ["random", "heuristic"] if args.agent == "both" else [args.agent]
    summaries: list[SimulationSummary] = []
    any_failures = False

    for name in agent_names:
        t0 = time.perf_counter()
        if args.workers == 1:
            if name == "random":
                factory = lambda seed: RandomAgent(seed=100_000 + seed)
            else:
                factory = lambda seed: HeuristicAgent()
            summary, _ = run_batch(
                factory,
                num_games=args.games,
                start_seed=args.start_seed,
                max_steps=args.max_steps,
                verify_invariants=True,
                verify_round_trip=args.verify_round_trip,
            )
        else:
            tasks = [
                (name, args.start_seed + offset, args.max_steps, args.verify_round_trip)
                for offset in range(args.games)
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(_run_one_worker, tasks))
            summary = summarize_results(name, args.start_seed, results)
        elapsed = time.perf_counter() - t0
        _print_summary(summary, elapsed)
        summaries.append(summary)
        if summary.exceptions > 0 or summary.stalled_games > 0:
            any_failures = True

    if args.output_json is not None:
        payload = {"summaries": [s.to_dict() for s in summaries]}
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote simulation summary to {args.output_json}")

    return 1 if any_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
