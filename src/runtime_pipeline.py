from __future__ import annotations

import logging

from src.runtime_phase1 import run_phase1_ingestion
from src.runtime_phase2 import run_phase2_role_mining
from src.runtime_phase3 import run_phase3_topology_and_exports
from src.benchmark import persist_benchmark_report
from src.config import PIPELINE_LABEL, PIPELINE_RELEASE, deterministic_run_id, load_client_config
from src.data_contracts import validate_outputs
from src.f8_exporter.output_manager import cleanup_legacy_outputs, persist_run_manifest
from utils.performance import configure_logging, detect_blas_backend, log_full_summary, set_runtime_context


def run_pipeline() -> None:
    cfg = load_client_config()
    run_id = deterministic_run_id(cfg)
    configure_logging(run_id=run_id, pipeline_release=PIPELINE_RELEASE)
    runtime_algorithms = cfg.get("runtime", {}).get("algorithms", {})
    set_runtime_context(
        org_inference_backend=str(runtime_algorithms.get("org_inference", "harmonic_label_propagation")),
        solver_backend=str(runtime_algorithms.get("sod_validator", "z3")),
        blas_backend=detect_blas_backend(),
    )
    logger = logging.getLogger("pipeline")
    logger.info("pipeline_start label=%s", PIPELINE_LABEL)
    try:
        cleanup_legacy_outputs()
        run_phase1_ingestion()
        run_phase2_role_mining()
        run_phase3_topology_and_exports()
        report = persist_benchmark_report()
        manifest = persist_run_manifest(report=report, client_config=cfg, run_id=run_id)
        validate_outputs()

        logger.info(
            "pipeline_complete tech_coverage=%.4f business_coverage=%.4f over=%.4f direct_roles=%.0f composites=%.0f business_roles=%.0f",
            report["quality_metrics"].get("coverage", 0.0),
            report["quality_metrics"].get("business_role_coverage_ratio", 0.0),
            report["quality_metrics"].get("over_entitlement_ratio", 0.0),
            report["quality_metrics"].get("num_roles", 0.0),
            report["quality_metrics"].get("num_composite_roles", 0.0),
            report["quality_metrics"].get("num_business_roles", 0.0),
        )
        logger.info(
            "business_assignment_mix pt_only_ratio=%.4f pt_plus_extras_ratio=%.4f pt_plus_composite_ratio=%.4f pt_plus_simple_ratio=%.4f composite_reuse=%.4f",
            report["quality_metrics"].get("users_pt_only_ratio", 0.0),
            report["quality_metrics"].get("users_pt_plus_extras_ratio", 0.0),
            report["quality_metrics"].get("pt_plus_composite_ratio", 0.0),
            report["quality_metrics"].get("pt_plus_simple_ratio", 0.0),
            report["quality_metrics"].get("composite_reuse_ratio", 0.0),
        )
        logger.info(
            "factorization_summary bmf_rank=%.0f bmf_bank=%.0f bmf_cov=%.4f tensor_rank=%.0f tensor_floor=%.0f tensor_mass=%.4f",
            report["quality_metrics"].get("bmf_rank_selected", 0.0),
            report["quality_metrics"].get("bmf_candidate_bank_size", 0.0),
            report["quality_metrics"].get("bmf_reconstruction_coverage", 0.0),
            report["quality_metrics"].get("tensor_rank_selected", 0.0),
            report["quality_metrics"].get("tensor_rank_floor", 0.0),
            report["quality_metrics"].get("tensor_explained_mass", 0.0),
        )
        logger.info(
            "pt_cover composites_used=%.0f residual_simples_ratio=%.4f internal_composite_ratio=%.4f component_compression=%.4f",
            round(
                report["quality_metrics"].get("pt_internal_composite_ratio", 0.0)
                * report["quality_metrics"].get("average_components_per_business_role", 0.0)
                * report["quality_metrics"].get("num_business_roles", 0.0),
                0,
            ),
            report["quality_metrics"].get("pt_internal_simple_residual_ratio", 0.0),
            report["quality_metrics"].get("pt_internal_composite_ratio", 0.0),
            report["quality_metrics"].get("business_role_component_compression_ratio", 0.0),
        )
        logger.info(
            "artifacts_ready output_dir=output manifest=%s artifacts=%d",
            "run_manifest.json",
            len(manifest.get("artifacts", [])),
        )
    finally:
        log_full_summary()
