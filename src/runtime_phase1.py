from __future__ import annotations

import json
import logging

from src.config import (
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_SEMANTIC_LINKS,
    DATA_DIR,
    DICT_EMPIRICAL_ORG,
    DICT_SU24,
    GRC_CATALOG_JSON,
    GRC_CATALOG_NPZ,
    NON_TCODE_EXECUTIONS,
    PIPELINE_RELEASE,
    AGR_NON_TRAN,
    TCODE_CANONICALIZATION_REPORT,
    TX_EMBEDDINGS,
    deterministic_run_id,
    load_client_config,
)
from src.f1_data_loader.preprocessor import SAPDataPreprocessor
from src.f1_data_loader.grc_catalog import save_grc_catalog
from src.f2_analyzer.process_miner import ProcessMiner
from src.f2_analyzer.time_series import TimeSeriesAnalyzer
from src.f8_exporter.sap_csv_formatter import SAPCSVExportFormatter
from utils.performance import configure_logging, log_phase_end, log_phase_start, measure_performance, set_runtime_context


@measure_performance()
def run_phase1_ingestion() -> None:
    cfg_hint = load_client_config()
    configure_logging(run_id=deterministic_run_id(cfg_hint), pipeline_release=PIPELINE_RELEASE)
    log_phase_start("F1", "ingesta holística, process mining y dinámica temporal")

    preprocessor = SAPDataPreprocessor(data_dir=DATA_DIR)
    data = preprocessor.process_all()
    cfg = data["client_config"]
    thresholds = cfg.get("thresholds", {})
    rules = cfg.get("rules", {})
    flags = cfg.get("flags", {})

    df_trt = data["df_trt"]
    sessionized = data["sessionized_trt"]
    valid_users = data["valid_users"]
    su24_dict = data["su24_dict"]
    empirical_org_data = data["empirical_org_data"]
    grc_catalog = data["grc_catalog"]["catalog"]
    grc_stats = data["grc_catalog"]["stats"]
    quality = data.get("data_quality_report", {})
    compliance_report = data.get("normative_filter_report", {})
    se16_bucket = data.get("se16_bucket", {})
    non_tcode_executions = data.get("non_tcode_executions", [])
    tcode_alias_map = data.get("tcode_alias_map", {})
    tcode_canonicalization_report = data.get("tcode_canonicalization_report", {})
    set_runtime_context(
        solver_backend=str(cfg.get("runtime", {}).get("algorithms", {}).get("sod_validator", "z3")),
        grc_matrix_shapes=(
            f"tx_func={grc_catalog.tx_func_matrix.shape[0]}x{grc_catalog.tx_func_matrix.shape[1]};"
            f"risk_func={grc_catalog.risk_func_matrix.shape[0]}x{grc_catalog.risk_func_matrix.shape[1]}"
        ),
    )

    with open(DICT_SU24, "w", encoding="utf-8") as f:
        json.dump(su24_dict, f, indent=4, ensure_ascii=False, sort_keys=True)
    with open(DICT_EMPIRICAL_ORG, "w", encoding="utf-8") as f:
        json.dump(empirical_org_data, f, indent=4, ensure_ascii=False, sort_keys=True)
    save_grc_catalog(grc_catalog, GRC_CATALOG_NPZ, GRC_CATALOG_JSON)

    analyzer = TimeSeriesAnalyzer(
        entropy_threshold=float(thresholds.get("entropy_threshold", 0.40)),
        noise_percentile=float(thresholds.get("noise_percentile", 0.05)),
    )
    core_tcodes, seasonal_tcodes, noise_dict, classification = analyzer.analyze_seasonality(
        df_trt=df_trt,
        valid_users=set(valid_users),
        ignored_txs=set(map(str.upper, rules.get("blacklist_tcodes", []))),
        exception_txs=set(map(str.upper, rules.get("exception_tcodes", []))),
        task_weights={str(k).upper(): float(v) for k, v in rules.get("task_weights", {}).items()},
        ubiquitous_threshold=float(thresholds.get("ubiquitous_threshold", 0.80)),
        entropy_threshold=float(thresholds.get("entropy_threshold", 0.40)),
    )

    semantic_payload = {"semantic_links": [], "transition_stats": [], "locked_components": []}
    workflow_payload = {"workflow_atoms": [], "process_model_summary": {}}
    embedding_payload = {"tx_embeddings": {}, "nearest_neighbors": {}, "embedding_dim": int(cfg.get("runtime", {}).get("thresholds", {}).get("embedding_dim", 128))}
    if flags.get("enable_process_mining", True):
        miner = ProcessMiner(
            prob_threshold=float(thresholds.get("markov_prob", 0.95)),
            min_support=int(thresholds.get("markov_min_support", 20)),
        )
        workflow_payload = miner.build_workflow_atoms(sessionized, cfg)
        semantic_payload = {
            "semantic_links": workflow_payload.get("semantic_links", []),
            "transition_stats": workflow_payload.get("transition_stats", []),
            "locked_components": workflow_payload.get("locked_components", []),
            "workflow_atoms": workflow_payload.get("workflow_atoms", []),
            "process_model_summary": workflow_payload.get("process_model_summary", {}),
        }
        # Si hay lock fuerte, garantizamos presencia de ambos t-codes en core.
        for edge in semantic_payload.get("semantic_links", []):
            core_tcodes.append(edge["from"])
            core_tcodes.append(edge["to"])
        core_tcodes = sorted(set(core_tcodes))
        classification["core"] = core_tcodes
    classification["core"] = sorted(set(classification.get("core", core_tcodes)))
    classification["seasonal"] = sorted(set(classification.get("seasonal", seasonal_tcodes)))
    embedding_payload = analyzer.build_graph_embeddings(sessionized, cfg)

    noise_dict["normative_blocked"] = sorted(
        set(compliance_report.get("hard_blocked_tcodes", {}).keys())
        | set(compliance_report.get("table_blocked_tcodes", {}).keys())
    )
    noise_dict["se16_isolated"] = sorted({tx for vals in se16_bucket.values() for tx in vals})
    classification["noise"] = noise_dict
    with open(CHECKPOINT_CLASSIFICATION, "w", encoding="utf-8") as f:
        json.dump(classification, f, indent=4, ensure_ascii=False, sort_keys=True)
    with open(CHECKPOINT_SEMANTIC_LINKS, "w", encoding="utf-8") as f:
        json.dump(semantic_payload, f, indent=4, ensure_ascii=False, sort_keys=True)
    with open(TX_EMBEDDINGS, "w", encoding="utf-8") as f:
        json.dump(embedding_payload, f, indent=4, ensure_ascii=False, sort_keys=True)
    with open(NON_TCODE_EXECUTIONS, "w", encoding="utf-8") as f:
        json.dump(non_tcode_executions, f, indent=4, ensure_ascii=False, sort_keys=True)
    with open(TCODE_CANONICALIZATION_REPORT, "w", encoding="utf-8") as f:
        json.dump(
            {
                **tcode_canonicalization_report,
                "tcode_alias_map": tcode_alias_map,
            },
            f,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
        )
    with open(CHECKPOINT_COMPLIANCE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "normative_filter_report": compliance_report,
                "se16_bucket": se16_bucket,
                "grc_catalog_stats": grc_stats,
                "non_tcode_rows": len(non_tcode_executions),
                "canonicalized_rows": int(compliance_report.get("canonicalized_rows", 0)),
                "distinct_aliases_collapsed": int(tcode_canonicalization_report.get("distinct_aliases_collapsed", 0)),
            },
            f,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
        )
    SAPCSVExportFormatter(data_dir=DATA_DIR).write_non_tran_executions(non_tcode_executions, AGR_NON_TRAN)

    logging.info(
        "[F1] users=%d trt_rows=%d core=%d seasonal=%d strong_links=%d",
        len(valid_users),
        len(df_trt),
        len(core_tcodes),
        len(seasonal_tcodes),
        len(semantic_payload.get("semantic_links", [])),
    )
    logging.info(
        "[F1][PIPELINE] workflow_atoms=%d embeddings=%d dim=%d grc_risks=%d non_tran=%d aliases=%d",
        len(workflow_payload.get("workflow_atoms", [])),
        len(embedding_payload.get("tx_embeddings", {})),
        int(embedding_payload.get("embedding_dim", 0)),
        len(grc_catalog.risk_ids),
        len(non_tcode_executions),
        int(tcode_canonicalization_report.get("distinct_aliases_collapsed", 0)),
    )
    logging.info("[F1] quality_report=%s", quality)
    logging.info(
        "[F1] compliance purged=%d (%.2f%%) se16_bucket_users=%d",
        int(compliance_report.get("purged_rows", 0)),
        100.0 * float(compliance_report.get("purged_ratio", 0.0)),
        int(compliance_report.get("se16_bucket_users", 0)),
    )
    log_phase_end(
        "F1",
        users=len(valid_users),
        trt_rows=len(df_trt),
        core=len(core_tcodes),
        seasonal=len(seasonal_tcodes),
        workflow_atoms=len(workflow_payload.get("workflow_atoms", [])),
        grc_risks=len(grc_catalog.risk_ids),
        non_tran=len(non_tcode_executions),
    )
