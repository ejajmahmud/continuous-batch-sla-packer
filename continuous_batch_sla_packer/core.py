"""Core discrete-event iteration-level scheduler with chunked prefill and KV preemption."""
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Tuple


class SchedulerError(ValueError):
    """Raised when scheduler configuration or request parameters are invalid."""


class PreemptionPolicy(str, Enum):
    """Policy used to reclaim KV slots when active decodes exceed memory."""

    RECOMPUTE_NEWEST = "recompute_newest"
    LOWEST_PRIORITY = "lowest_priority"


@dataclass(frozen=True)
class InferenceRequest:
    """Incoming LLM generation request."""

    request_id: str
    arrival_ms: float
    prompt_tokens: int
    max_output_tokens: int
    priority: int = 0


@dataclass(frozen=True)
class SchedulerConfig:
    """Iteration-level continuous batching configuration."""

    max_kv_slots: int = 2048
    max_batch_tokens: int = 512
    prefill_chunk_size: int = 256
    base_step_ms: float = 12.0
    per_token_step_ms: float = 0.04
    ttft_slo_ms: float = 500.0
    itl_slo_ms: float = 60.0
    preemption_policy: PreemptionPolicy = PreemptionPolicy.RECOMPUTE_NEWEST


@dataclass(frozen=True)
class RequestTrace:
    """Completed request execution trace and SLO evaluation."""

    request_id: str
    arrival_ms: float
    first_token_ms: float
    completion_ms: float
    ttft_ms: float
    mean_itl_ms: float
    max_itl_ms: float
    preemptions: int
    ttft_slo_met: bool
    itl_slo_met: bool


@dataclass(frozen=True)
class SimulationResult:
    """Aggregate continuous batching metrics across all requests."""

    traces: Tuple[RequestTrace, ...]
    total_duration_ms: float
    total_generated_tokens: int
    throughput_tok_per_s: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p95_itl_ms: float
    max_itl_ms: float
    peak_kv_utilization: float
    total_preemptions: int
    ttft_slo_attainment: float
    itl_slo_attainment: float


@dataclass
class _ActiveState:
    req: InferenceRequest
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    first_token_ms: Optional[float] = None
    last_token_ms: Optional[float] = None
    itl_samples: List[float] = field(default_factory=list)
    preemptions: int = 0
    admitted_order: int = 0

    @property
    def kv_slots_held(self) -> int:
        return self.prefilled_tokens + self.generated_tokens

    @property
    def is_prefill_done(self) -> bool:
        return self.prefilled_tokens >= self.req.prompt_tokens

    @property
    def is_done(self) -> bool:
        return self.generated_tokens >= self.req.max_output_tokens


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _validate(requests: Sequence[InferenceRequest], cfg: SchedulerConfig) -> None:
    if cfg.max_kv_slots < 1 or cfg.max_batch_tokens < 1 or cfg.prefill_chunk_size < 1:
        raise SchedulerError("KV slots, max_batch_tokens, and prefill_chunk_size must be >= 1.")
    if cfg.base_step_ms <= 0 or cfg.per_token_step_ms < 0:
        raise SchedulerError("Step latencies must be positive/non-negative.")
    seen = set()
    for r in requests:
        if r.request_id in seen:
            raise SchedulerError(f"Duplicate request_id: {r.request_id}")
        seen.add(r.request_id)
        if r.arrival_ms < 0 or r.prompt_tokens < 1 or r.max_output_tokens < 1:
            raise SchedulerError(f"Invalid request dimensions on {r.request_id}")
        if r.prompt_tokens + r.max_output_tokens > cfg.max_kv_slots:
            raise SchedulerError(
                f"Request {r.request_id} requires {r.prompt_tokens + r.max_output_tokens} KV slots > max_kv_slots {cfg.max_kv_slots}"
            )


def simulate_continuous_batching(
    requests: Sequence[InferenceRequest],
    config: Optional[SchedulerConfig] = None,
) -> SimulationResult:
    """Run iteration-level continuous batching with chunked prefill and KV preemption."""
    cfg = config or SchedulerConfig()
    _validate(requests, cfg)

    if not requests:
        return SimulationResult(
            traces=(),
            total_duration_ms=0.0,
            total_generated_tokens=0,
            throughput_tok_per_s=0.0,
            p50_ttft_ms=0.0,
            p95_ttft_ms=0.0,
            p95_itl_ms=0.0,
            max_itl_ms=0.0,
            peak_kv_utilization=0.0,
            total_preemptions=0,
            ttft_slo_attainment=1.0,
            itl_slo_attainment=1.0,
        )

    pending = sorted(requests, key=lambda r: (r.arrival_ms, -r.priority, r.request_id))
    waiting: List[_ActiveState] = []
    running: List[_ActiveState] = []
    completed: List[RequestTrace] = []

    now_ms = pending[0].arrival_ms
    next_arrival_idx = 0
    admit_seq = 0
    peak_kv_used = 0
    total_preemptions = 0
    all_itls: List[float] = []

    def used_kv() -> int:
        return sum(s.kv_slots_held for s in running)

    while next_arrival_idx < len(pending) or waiting or running:
        while next_arrival_idx < len(pending) and pending[next_arrival_idx].arrival_ms <= now_ms:
            waiting.append(_ActiveState(req=pending[next_arrival_idx]))
            next_arrival_idx += 1

        if not waiting and not running:
            now_ms = pending[next_arrival_idx].arrival_ms
            continue

        waiting.sort(key=lambda s: (-s.req.priority, s.req.arrival_ms, s.req.request_id))

        still_waiting: List[_ActiveState] = []
        current_kv = used_kv()
        for state in waiting:
            needed_now = min(cfg.prefill_chunk_size, state.req.prompt_tokens - state.prefilled_tokens)
            if current_kv + needed_now <= cfg.max_kv_slots:
                admit_seq += 1
                state.admitted_order = admit_seq
                running.append(state)
                current_kv += needed_now
            else:
                still_waiting.append(state)
        waiting = still_waiting

        decode_ready = [s for s in running if s.is_prefill_done and not s.is_done]
        while used_kv() + len(decode_ready) > cfg.max_kv_slots and len(running) > 1:
            if cfg.preemption_policy == PreemptionPolicy.LOWEST_PRIORITY:
                victim = min(running, key=lambda s: (s.req.priority, -s.admitted_order))
            else:
                victim = max(running, key=lambda s: s.admitted_order)
            running.remove(victim)
            victim.prefilled_tokens = 0
            victim.generated_tokens = 0
            victim.first_token_ms = None
            victim.last_token_ms = None
            victim.itl_samples.clear()
            victim.preemptions += 1
            total_preemptions += 1
            waiting.insert(0, victim)
            decode_ready = [s for s in running if s.is_prefill_done and not s.is_done]

        batch_tokens_left = cfg.max_batch_tokens
        scheduled_decodes: List[_ActiveState] = []
        for s in running:
            if s.is_prefill_done and not s.is_done and batch_tokens_left >= 1:
                scheduled_decodes.append(s)
                batch_tokens_left -= 1

        scheduled_prefills: List[Tuple[_ActiveState, int]] = []
        kv_headroom = cfg.max_kv_slots - used_kv() - len(scheduled_decodes)
        for s in running:
            if not s.is_prefill_done and batch_tokens_left > 0 and kv_headroom > 0:
                rem_prompt = s.req.prompt_tokens - s.prefilled_tokens
                max_prefill_fit = kv_headroom - 1 if kv_headroom <= rem_prompt else kv_headroom
                chunk = min(rem_prompt, cfg.prefill_chunk_size, batch_tokens_left, max_prefill_fit)
                if chunk > 0:
                    scheduled_prefills.append((s, chunk))
                    batch_tokens_left -= chunk
                    kv_headroom -= chunk + (1 if chunk == rem_prompt else 0)

        step_tokens = len(scheduled_decodes) + sum(c for _, c in scheduled_prefills)
        if step_tokens == 0:
            step_tokens = 1
        step_ms = cfg.base_step_ms + step_tokens * cfg.per_token_step_ms
        now_ms += step_ms

        for s in scheduled_decodes:
            s.generated_tokens += 1
            if s.last_token_ms is not None:
                itl = now_ms - s.last_token_ms
                s.itl_samples.append(itl)
                all_itls.append(itl)
            s.last_token_ms = now_ms

        for s, chunk in scheduled_prefills:
            s.prefilled_tokens += chunk
            if s.is_prefill_done and s.generated_tokens == 0:
                s.generated_tokens += 1
                s.first_token_ms = now_ms
                s.last_token_ms = now_ms

        peak_kv_used = max(peak_kv_used, used_kv())

        still_running: List[_ActiveState] = []
        for s in running:
            if s.is_done:
                ft = s.first_token_ms if s.first_token_ms is not None else now_ms
                ttft = ft - s.req.arrival_ms
                mean_itl = sum(s.itl_samples) / len(s.itl_samples) if s.itl_samples else 0.0
                max_itl = max(s.itl_samples) if s.itl_samples else 0.0
                completed.append(
                    RequestTrace(
                        request_id=s.req.request_id,
                        arrival_ms=s.req.arrival_ms,
                        first_token_ms=round(ft, 4),
                        completion_ms=round(now_ms, 4),
                        ttft_ms=round(ttft, 4),
                        mean_itl_ms=round(mean_itl, 4),
                        max_itl_ms=round(max_itl, 4),
                        preemptions=s.preemptions,
                        ttft_slo_met=ttft <= cfg.ttft_slo_ms,
                        itl_slo_met=max_itl <= cfg.itl_slo_ms,
                    )
                )
            else:
                still_running.append(s)
        running = still_running

    completed.sort(key=lambda t: t.request_id)
    first_arrival = min(r.arrival_ms for r in requests)
    total_dur = max(1e-6, now_ms - first_arrival)
    total_gen = sum(r.max_output_tokens for r in requests)
    ttfts = [t.ttft_ms for t in completed]
    ttft_ok = sum(1 for t in completed if t.ttft_slo_met)
    itl_ok = sum(1 for t in completed if t.itl_slo_met)

    return SimulationResult(
        traces=tuple(completed),
        total_duration_ms=round(total_dur, 4),
        total_generated_tokens=total_gen,
        throughput_tok_per_s=round(total_gen / (total_dur / 1000.0), 4),
        p50_ttft_ms=_percentile(ttfts, 50.0),
        p95_ttft_ms=_percentile(ttfts, 95.0),
        p95_itl_ms=_percentile(all_itls, 95.0),
        max_itl_ms=round(max(all_itls) if all_itls else 0.0, 4),
        peak_kv_utilization=round(peak_kv_used / cfg.max_kv_slots, 4),
        total_preemptions=total_preemptions,
        ttft_slo_attainment=round(ttft_ok / len(completed), 4),
        itl_slo_attainment=round(itl_ok / len(completed), 4),
    )
