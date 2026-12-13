"""CLI entrypoint for continuous-batch-sla-packer."""
import argparse
import json
import sys
from typing import List, Optional

from .core import (
    InferenceRequest,
    PreemptionPolicy,
    SchedulerConfig,
    SchedulerError,
    simulate_continuous_batching,
)


def _demo_requests() -> List[InferenceRequest]:
    return [
        InferenceRequest("req-1", arrival_ms=0.0, prompt_tokens=600, max_output_tokens=20, priority=1),
        InferenceRequest("req-2", arrival_ms=5.0, prompt_tokens=180, max_output_tokens=12, priority=2),
        InferenceRequest("req-3", arrival_ms=15.0, prompt_tokens=320, max_output_tokens=16, priority=0),
        InferenceRequest("req-4", arrival_ms=25.0, prompt_tokens=150, max_output_tokens=10, priority=1),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="continuous-batch-sla-packer",
        description="Simulate iteration-level continuous LLM batching with chunked prefill and KV caps.",
    )
    parser.add_argument("--kv-slots", type=int, default=1200, help="Maximum KV slots")
    parser.add_argument("--chunk-size", type=int, default=256, help="Prefill chunk size")
    parser.add_argument("--max-batch-tokens", type=int, default=384, help="Max tokens per step")
    parser.add_argument(
        "--preemption",
        choices=[p.value for p in PreemptionPolicy],
        default=PreemptionPolicy.RECOMPUTE_NEWEST.value,
        help="KV preemption policy",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in workload")
    args = parser.parse_args(argv)

    try:
        cfg = SchedulerConfig(
            max_kv_slots=args.kv_slots,
            prefill_chunk_size=args.chunk_size,
            max_batch_tokens=args.max_batch_tokens,
            preemption_policy=PreemptionPolicy(args.preemption),
        )
        res = simulate_continuous_batching(_demo_requests(), cfg)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "throughput_tok_per_s": res.throughput_tok_per_s,
                    "p95_ttft_ms": res.p95_ttft_ms,
                    "p95_itl_ms": res.p95_itl_ms,
                    "peak_kv_utilization": res.peak_kv_utilization,
                    "total_preemptions": res.total_preemptions,
                    "ttft_slo_attainment": res.ttft_slo_attainment,
                    "itl_slo_attainment": res.itl_slo_attainment,
                },
                indent=2,
            )
        )
        return 0
    except SchedulerError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
