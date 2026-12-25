"""The headline reduction depends on what it is measured against."""
import importlib.util
import itertools
import math
from pathlib import Path

import pytest

from ccrp.baselines import (
    compress,
    compression_cost,
    no_cache_cost,
    parallel_streams_cost,
)
from ccrp.cost_model import CacheParams, Request, billed_cost
from ccrp.metrics import reduction_pct
from ccrp.scheduler import greedy_schedule
from ccrp.simulate import simulate_order
from ccrp.workloads import agentic_tooluse, multi_turn_chat

SLACK = 1_000_000.0


def _load_run_eval():
    path = Path(__file__).resolve().parents[1] / "docs" / "paper" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PARAMS = _load_run_eval().PARAMS


def _agentic():
    return agentic_tooluse(n_runs=4, steps_per_run=4, schema_tokens=3000,
                           step_suffix_tokens=150, output_tokens=80, seed=3)


def _naive(reqs, st):
    return simulate_order(sorted(reqs, key=lambda r: r.arrival_s), PARAMS, st)


def _shaped(reqs, st):
    return simulate_order(greedy_schedule(reqs, PARAMS, st, SLACK), PARAMS, st)


def test_paper_prices_are_per_million_dollars():
    # The paper states 3 and 15 dollars per million tokens.
    r = Request("r", "k", 0, 1_000_000, 0, 0.0)
    assert math.isclose(billed_cost(r, 0, False, PARAMS), 3.0)
    r = Request("r", "k", 0, 0, 1_000_000, 0.0)
    assert math.isclose(billed_cost(r, 0, False, PARAMS), 15.0)


def test_missing_every_time_costs_more_than_not_caching():
    reqs = _agentic()
    off = no_cache_cost(reqs, PARAMS)
    assert off < _naive(reqs, 100.0)
    assert reduction_pct(_naive(reqs, 100.0), _shaped(reqs, 100.0)) == pytest.approx(60.2, abs=0.05)
    assert reduction_pct(off, _shaped(reqs, 100.0)) == pytest.approx(51.8, abs=0.05)


def test_parallel_runs_match_shaping_without_a_scheduler():
    reqs = _agentic()
    assert parallel_streams_cost(reqs, PARAMS, 100.0) == pytest.approx(_shaped(reqs, 100.0))


def test_compression_composes_with_caching_and_is_cheaper():
    reqs = _agentic()
    uncached, _ = compression_cost(reqs, PARAMS, 0.4, 0.0)
    assert no_cache_cost(compress(reqs, 0.4), PARAMS) == pytest.approx(uncached)
    assert _shaped(compress(reqs, 0.4), 100.0) < _shaped(reqs, 100.0)


def test_chat_gain_is_confined_to_the_ttl_boundary():
    def red(think):
        c = multi_turn_chat(6, 5, 1500, 200, float(think), 2)
        return reduction_pct(_naive(c, 2.0), _shaped(c, 2.0))
    assert red(299) == pytest.approx(0.0, abs=1e-9)
    assert red(300) == pytest.approx(25.3, abs=0.05)
    assert red(310) == pytest.approx(0.0, abs=1e-9)


def _best(reqs, st):
    return min(simulate_order(list(o), PARAMS, st)
               for o in itertools.permutations(reqs))


def test_greedy_is_optimal_when_everything_is_queued():
    reqs = [Request(str(i), key, 3000, 150, 80, i * 1e-3)
            for i, key in enumerate("abcabca")]
    assert _shaped(reqs, 100.0) < _naive(reqs, 100.0)
    assert _shaped(reqs, 100.0) == pytest.approx(_best(reqs, 100.0))


def test_greedy_can_cost_more_than_arrival_order_when_arrivals_are_staggered():
    # Known limit: staying on the warm prefix lets the other one expire.
    arrivals = [("a", 219), ("b", 256), ("a", 265), ("a", 349),
                ("b", 422), ("b", 485), ("a", 505)]
    reqs = [Request(str(i), key, 3000, 150, 80, float(t))
            for i, (key, t) in enumerate(arrivals)]
    assert _shaped(reqs, 75.0) > _naive(reqs, 75.0)
    assert _naive(reqs, 75.0) == pytest.approx(_best(reqs, 75.0))
