# Cache-Aware Client-Side Request Planning for Black-Box LLM APIs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21386594.svg)](https://doi.org/10.5281/zenodo.21386594)

Lossless billed-cost reduction for applications that call a paid, per-token LLM API, by aligning requests to the provider's prompt cache. No model ownership, no quality loss, no extra local compute.

Research artifact plus a paper draft (Zenodo preprint, [DOI 10.5281/zenodo.21386594](https://doi.org/10.5281/zenodo.21386594)). 41 tests passing.

## The idea in one paragraph

If you consume an LLM through a black-box, per-token API, one invariant governs your bill: **you pay for the tokens the server processes, so relocating compute to the client changes nothing unless it reduces billable tokens or calls at fixed quality.** That rules out the popular tricks (client-side tokenization saves nothing, speculative decoding and split execution are impossible without the weights). It also leaves exactly one intervention that is both lossless and local-compute-free: arranging your requests so more of each prompt prefix hits the provider's cache. This repo formalizes that design space, gives a cost model and a taxonomy of what is even possible for an API consumer, and implements a greedy prefix-clustering scheduler that exploits the cache from the outside.

## Headline result

In simulation under representative public cache parameters (300s TTL, 1024-token minimum prefix, 0.1x cache read, 1.25x cache write), on an agentic tool-use workload of four runs, each with its own 3,000-token prefix, sent through one serial queue:

| per-step service time (s) | naive ($) | shaped ($) | reduction |
|---------------------------|-----------|------------|-----------|
| 10 | 0.0822 | 0.0822 | 0% |
| 40 | 0.0822 | 0.0822 | 0% |
| 75 | 0.2064 | 0.0822 | **60.2%** |
| 100 | 0.2064 | 0.0822 | **60.2%** |
| 150 | 0.2064 | 0.0822 | **60.2%** |
| 300 | 0.2064 | 0.2064 | 0% |

The structure is the point. Shaping helps in the band where the request rate is fast enough that grouped same-prefix calls land inside the cache window but the interleaved naive order does not. Too fast and the naive order already keeps the cache warm; too slow and even adjacent calls fall outside the window. We report where it fails, not just where it wins.

**What the 60.2% is measured against.** Naive here means one request in flight at a time, with cache writes paid on every call and never read back. Against stronger baselines at 100s the saving is smaller:

| compared with | server ($) | saving from shaping |
|---------------|-----------|---------------------|
| naive order, one request at a time, cache on | 0.2064 | 60.2% |
| naive order, one request at a time, cache off | 0.1704 | 51.8% |
| naive order, 1-hour TTL written at 2x | 0.1092 | 24.7% |
| four runs in parallel, no scheduler | 0.0822 | 0% |
| shaping plus 40% compression (lossy) | 0.0570 | negative: 31% cheaper than shaping alone |

So shaping pays when requests must go through one serial queue. If independent runs can go out in parallel, each stays warm by itself and the scheduler adds nothing. It also adds nothing when all runs share one prefix. The full 60.2% needs a slack budget of about 1,200s per request; at 600s it is 45.1% and at 300s it is 15.0%.

At a fixed operating point, cache shaping is cheaper than either lossy alternative **when those run without provider caching**. The local and quality costs are assumed inputs, not measurements:

| method | server ($) | local ($) | quality cost |
|--------|-----------|-----------|--------------|
| cache shaping | **0.0822** | **0.000** | **0.00** |
| prompt compression | 0.10992 | 0.160 | 0.15 |
| semantic caching | 0.11715 | 0.032 | 0.10 |
| naive | 0.2064 | 0.000 | 0.00 |

![Comparison plane](docs/paper/pareto_plane.png)

## Quickstart

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]"
pytest tests/            # 41 tests
python docs/paper/run_eval.py   # regenerates every table above and the figure
```

Minimal use of the planner:

```python
from ccrp.cost_model import CacheParams
from ccrp.pipeline import plan

params = CacheParams(ttl_s=300.0, min_prefix_tokens=1024, read_discount=0.1,
                     write_multiplier=1.25, input_price_per_1k=0.003, output_price_per_1k=0.015)

# Each raw item carries its prefix content (for cache-key derivation) and token counts.
raw = [
    {"id": "a", "prefix_parts": [{"sys": "agent one"}], "prefix_tokens": 2000,
     "suffix_tokens": 100, "output_tokens": 50, "arrival_s": 0.0},
    # ...
]
result = plan(raw, params, service_time_s=100.0, max_slack_s=10_000.0)
print(result["naive_cost"], result["shaped_cost"], result["order"])
```

## What is in here

| Path | What it is |
|------|------------|
| `ccrp/cost_model.py`, `ccrp/cache_sim.py` | Billed-cost model and a provider prompt-cache simulator (TTL, min prefix, read/write pricing) |
| `ccrp/canonicalize.py`, `ccrp/clustering.py` | Byte-stable prefix-key derivation and prefix grouping |
| `ccrp/scheduler.py` | The greedy prefix-clustering scheduler (the centerpiece) |
| `ccrp/simulate.py`, `ccrp/pipeline.py` | Order pricing and the end-to-end canonicalize, cluster, schedule, price chain |
| `ccrp/workloads.py`, `ccrp/baselines.py` | Agentic and chat workloads, plus compression and semantic-cache baselines |
| `ccrp/eval.py`, `ccrp/metrics.py`, `ccrp/figures.py` | Experiment driver, metrics, and the comparison-plane figure |
| `ccrp/characterize.py` | Recovers real provider cache parameters from usage telemetry (provider SDKs imported only behind a main guard) |
| `docs/paper/` | The paper draft, the figure, and the deterministic reproduction script |

The package is tokenizer-agnostic: it works in token counts, so the simulator and scheduler need no live model.

## Status and caveats

This is a draft. The results are simulation under representative cache parameters, not an end-to-end live-API study. The `characterize` module exists to recover real parameters from provider telemetry, which is the calibration step that would turn these numbers into measured ones. The chat workload uses a v1 approximation of growing prefixes, the scheduler is greedy (it matched brute force on small fully queued instances, but recovered under half of the possible saving with staggered arrivals and sometimes cost more than arrival order), and a single tenant is modeled with time-to-live eviction only. See `docs/paper/` for the full write-up, including related work and limitations.

The live calibration step (`docs/paper/characterize_live.py`) sends real, paid Anthropic/OpenAI requests, so by default nobody but the author can reproduce or re-check its numbers. Run it once with `--record` to save a cassette of the provider responses (via [cassette-fn](https://pypi.org/project/cassette-fn/)), commit that file, and anyone can then run it with `--replay` to reproduce the exact same recovered numbers offline, with no API key and no network call.

## Citation

If you use this work, please cite the Zenodo preprint:

```bibtex
@misc{chittori2026ccrp,
  author       = {Chittori, Prajjwal},
  title        = {Cache-Aware Client-Side Request Planning for Black-Box LLM APIs},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21386594},
  url          = {https://doi.org/10.5281/zenodo.21386594}
}
```
