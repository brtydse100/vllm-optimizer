# Glossary

Short definitions of the terms used in the configuration and
[reports](reports.md). For how the terms combine in one experiment, see
[How the terms fit together](#how-the-terms-fit-together).

## Run

One complete execution of an experiment, started with
`vllm-opt --config experiment.yaml`. A run writes `report.html`,
`result.json`, and `results.csv` under `runs/<experiment>/<run-id>/` and
contains the baseline plus every search trial. The YAML key `benchmark.runs`
also lists benchmark definitions; each entry is a "named run", or
**benchmark**, not a separate experiment run. See
[Reports](reports.md#read-the-result).

## Trial

One server configuration evaluated within a run: a resolved set of tuned
settings, or the fixed `server` settings for the baseline trial. Each trial
starts vLLM with its configuration and runs every named benchmark. Trials are
what the sampler proposes and what scoring ranks; the baseline runs first for
comparison unless `baseline.enabled: false`. See
[Score and baseline](search-and-scoring.md#score-and-baseline).

## Benchmark

One named entry under `benchmark.runs`, such as `throughput`. It selects the
backend (`guidellm` by default, or `vllm` Bench Serve) and defines the load
that backend sends to each trial's server. All named benchmarks must be
covered and eligible for a trial to rank. See
[Benchmark runs](configuration.md#benchmark-runs) and
[Benchmark configuration](benchmarks/benchmarking.md).

## Workload

The requests a benchmark sends to a trial server: the traffic profile, the
dataset and prompt/output shape, and request limits. With GuideLLM, a named
run defines it through `profile`, `constraints`, and `data`; with vLLM Bench
Serve, through `args`. Metrics are recorded per workload, and eligible
workload values are averaged within each named benchmark. See
[Datasets and workloads](benchmarks/benchmark-data.md).

## Repeat

One measured execution of a named benchmark against a trial server.
`benchmark.repeats` sets how many measured repeats run (default four), and
`benchmark.warmup_repeats` adds discarded warmups that are not counted. A
trial needs at least `benchmark.min_repeats` eligible repeats for every named
benchmark; by default, that is all of them up to four, or two with
`adaptive_repeats`. Scores average eligible
repeats, and confidence intervals and drift checks use those measurements.
See [Repeats and errors](benchmarks/benchmark-repeats.md).

## How the terms fit together

1. One experiment **run** evaluates the baseline and the search **trials**.
2. Each **trial** runs every named **benchmark** against one server configuration.
3. Each **benchmark** sends its **workload** to the server.
4. Each **repeat** is one measurement; repeats are averaged into the
   benchmark score, and benchmark scores are averaged into the trial score.

See [Score and baseline](search-and-scoring.md#score-and-baseline) for the
full aggregation rules.
