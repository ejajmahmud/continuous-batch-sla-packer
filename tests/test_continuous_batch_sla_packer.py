"""Unit tests for continuous_batch_sla_packer."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from continuous_batch_sla_packer import (
    InferenceRequest,
    PreemptionPolicy,
    SchedulerConfig,
    SchedulerError,
    simulate_continuous_batching,
)
from continuous_batch_sla_packer.cli import main


class TestContinuousBatchSlaPacker(unittest.TestCase):
    def test_chunked_prefill_bounds_itl_compared_to_unbounded_prefill(self) -> None:
        reqs = [
            InferenceRequest("decode-early", arrival_ms=0.0, prompt_tokens=64, max_output_tokens=20),
            InferenceRequest("long-prefill", arrival_ms=15.0, prompt_tokens=1024, max_output_tokens=8),
        ]
        chunked = simulate_continuous_batching(
            reqs,
            SchedulerConfig(max_kv_slots=4096, max_batch_tokens=256, prefill_chunk_size=128, per_token_step_ms=0.1),
        )
        unchunked = simulate_continuous_batching(
            reqs,
            SchedulerConfig(max_kv_slots=4096, max_batch_tokens=2048, prefill_chunk_size=1024, per_token_step_ms=0.1),
        )
        self.assertLess(chunked.max_itl_ms, unchunked.max_itl_ms)

    def test_kv_cap_triggers_preemption_and_recovers_all_requests(self) -> None:
        reqs = [
            InferenceRequest("r1", arrival_ms=0.0, prompt_tokens=50, max_output_tokens=40, priority=2),
            InferenceRequest("r2", arrival_ms=0.0, prompt_tokens=50, max_output_tokens=40, priority=1),
        ]
        res = simulate_continuous_batching(
            reqs,
            SchedulerConfig(
                max_kv_slots=120,
                max_batch_tokens=120,
                prefill_chunk_size=50,
                preemption_policy=PreemptionPolicy.LOWEST_PRIORITY,
            ),
        )
        self.assertGreaterEqual(res.total_preemptions, 1)
        self.assertLessEqual(res.peak_kv_utilization, 1.0)
        self.assertEqual(len(res.traces), 2)
        self.assertEqual(res.total_generated_tokens, 80)

    def test_empty_and_oversized_request_errors(self) -> None:
        empty = simulate_continuous_batching([])
        self.assertEqual(empty.total_generated_tokens, 0)

        with self.assertRaises(SchedulerError):
            simulate_continuous_batching(
                [InferenceRequest("huge", arrival_ms=0.0, prompt_tokens=500, max_output_tokens=50)],
                SchedulerConfig(max_kv_slots=100),
            )

    def test_cli_demo_and_error(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["--demo", "--kv-slots", "1200"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["throughput_tok_per_s"], 0.0)

        err = io.StringIO()
        with redirect_stderr(err):
            rc_err = main(["--kv-slots", "0"])
        self.assertEqual(rc_err, 1)
