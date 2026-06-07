# tokbench

`tokbench` is a CLI benchmark for OpenAI-compatible `chat/completions`
services. It does not call `/v1/models`; model names come from the config file.

The first version focuses on commercial readiness signals:

- success rate and error classes
- p50/p90/p95/p99 latency
- time to first token (TTFT)
- output tokens per second
- stepped context length degradation
- prefix cache cold/warm comparison
- stepped QPS plus concurrency capacity tests

## Quick start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[test]"
cp config.example.yaml config.yaml
export CUSTOMER_A_API_KEY="..."
tokbench smoke --config config.yaml
tokbench run --config config.yaml --scenario capacity
tokbench report --input results/latest.jsonl --config config.yaml
```

## Config

See `config.example.yaml`.

API keys are read from environment variables. Do not put plaintext secrets in
the config file.

## Commands

```bash
tokbench smoke --config config.yaml
tokbench run --config config.yaml --scenario baseline
tokbench run --config config.yaml --scenario context
tokbench run --config config.yaml --scenario cache
tokbench run --config config.yaml --scenario capacity
tokbench run --config config.yaml --scenario all
tokbench report --input results/run-20260607-120000.jsonl --config config.yaml
```

## Output

- `results/*.jsonl`: one structured record per request
- `reports/summary.csv`: grouped metrics
- `reports/report.md`: model rankings and capacity summary

When the service does not return token usage, token counts are estimated and the
record/report marks `estimated_tokens=true`.
