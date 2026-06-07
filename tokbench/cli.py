from __future__ import annotations

import argparse
import asyncio
import shutil
from datetime import datetime
from pathlib import Path

from .config import BenchConfig, SLOConfig, load_config
from .reporting import read_jsonl, summarize_records, write_jsonl, write_markdown_report, write_summary_csv
from .runner import BenchmarkRunner


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "smoke":
        return asyncio.run(_cmd_smoke(args))
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "report":
        return _cmd_report(args)
    parser.print_help()
    return 2


async def _cmd_smoke(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    runner = BenchmarkRunner(config)
    records = await runner.smoke()
    output = _default_result_path(args.output)
    _write_results(output, records)
    _write_reports(config, output, args.report_dir)
    _print_result(output, records)
    return 0 if all(record.success for record in records) else 1


async def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    runner = BenchmarkRunner(config)
    records = await runner.run(args.scenario, requests=args.requests)
    output = _default_result_path(args.output)
    _write_results(output, records)
    _write_reports(config, output, args.report_dir)
    _print_result(output, records)
    return 0 if records and all(record.success for record in records) else 1


def _cmd_report(args: argparse.Namespace) -> int:
    config = load_config(args.config) if args.config else None
    records = read_jsonl(args.input)
    rows = summarize_records(
        records,
        _service_slos(config) if config else None,
        default_slo=config.slo if config else None,
    )
    report_dir = Path(args.report_dir)
    write_summary_csv(report_dir / "summary.csv", rows)
    write_markdown_report(report_dir / "report.md", rows)
    print(f"wrote {report_dir / 'summary.csv'}")
    print(f"wrote {report_dir / 'report.md'}")
    return 0


def _write_reports(config, result_path: str | Path, report_dir: str | Path) -> None:  # type: ignore[no-untyped-def]
    records = read_jsonl(result_path)
    rows = summarize_records(records, _service_slos(config), default_slo=config.slo)
    report_dir = Path(report_dir)
    write_summary_csv(report_dir / "summary.csv", rows)
    write_markdown_report(report_dir / "report.md", rows)


def _write_results(output: Path, records) -> None:  # type: ignore[no-untyped-def]
    write_jsonl(output, records)
    latest = output.parent / "latest.jsonl"
    if output.name != latest.name:
        shutil.copyfile(output, latest)


def _service_slos(config: BenchConfig) -> dict[str, SLOConfig]:
    return {service.name: service.slo for service in config.services}


def _print_result(output: str | Path, records) -> None:  # type: ignore[no-untyped-def]
    successes = sum(1 for item in records if item.success)
    print(f"wrote {output}")
    print(f"requests={len(records)} successes={successes} failures={len(records) - successes}")


def _default_result_path(path: str | None) -> Path:
    if path:
        output = Path(path)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = Path("results") / f"run-{stamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokbench")
    subparsers = parser.add_subparsers(dest="command")

    smoke = subparsers.add_parser("smoke", help="run one request per configured model")
    smoke.add_argument("--config", required=True)
    smoke.add_argument("--output")
    smoke.add_argument("--report-dir", default="reports")

    run = subparsers.add_parser("run", help="run benchmark scenarios")
    run.add_argument("--config", required=True)
    run.add_argument("--scenario", choices=["baseline", "context", "cache", "capacity", "all"], required=True)
    run.add_argument("--requests", type=int, help="override request count for non-capacity scenarios")
    run.add_argument("--output")
    run.add_argument("--report-dir", default="reports")

    report = subparsers.add_parser("report", help="build reports from JSONL records")
    report.add_argument("--input", required=True)
    report.add_argument("--config")
    report.add_argument("--report-dir", default="reports")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
