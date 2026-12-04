from __future__ import annotations

import argparse
from typing import Callable

from src.runtime_pipeline import run_pipeline
from src.runtime_phase1 import run_phase1_ingestion
from src.runtime_phase2 import run_phase2_role_mining
from src.runtime_phase3 import run_phase3_topology_and_exports
from src.runtime_readiness import main as run_runtime_readiness


def _dispatch(handler: Callable[[], int | None]) -> int:
    result = handler()
    return int(result or 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sap-role-miner",
        description="Production backend pipeline for SAP RBAC mining and export.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("run", help="Run the full backend pipeline.")
    subparsers.add_parser("phase1", help="Run ingestion, process mining and embeddings.")
    subparsers.add_parser("phase2", help="Run candidate mining and multi-objective optimization.")
    subparsers.add_parser("phase3", help="Run topology, validation and export generation.")
    subparsers.add_parser("check-runtime", help="Validate runtime readiness and banned imports.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return _dispatch(run_pipeline)
    if args.command == "phase1":
        return _dispatch(run_phase1_ingestion)
    if args.command == "phase2":
        return _dispatch(run_phase2_role_mining)
    if args.command == "phase3":
        return _dispatch(run_phase3_topology_and_exports)
    if args.command == "check-runtime":
        return _dispatch(run_runtime_readiness)

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
