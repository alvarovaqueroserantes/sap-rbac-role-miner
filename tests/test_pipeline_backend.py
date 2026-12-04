from __future__ import annotations

import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    ATOMIC_ROLE_CATALOG,
    BENCHMARK_REPORT,
    BMF_FACTORIZATION_REPORT,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_SEMANTIC_LINKS,
    COMPOSITE_ROLES_JSON,
    BUSINESS_ROLES_CSV,
    BUSINESS_ROLES_JSON,
    DICT_EMPIRICAL_ORG,
    DICT_SU24,
    GRC_CATALOG_JSON,
    ICEBERG_PRUNING_REPORT,
    MINING_DIAGNOSTICS,
    NOMENCLATURE_REGISTRY_JSON,
    NON_TCODE_EXECUTIONS,
    TCODE_CANONICALIZATION_REPORT,
    AGR_AGRS,
    AGR_NON_TRAN,
    AGR_USERS,
    ROLE_USER_MAP,
    ROLES_HIERARCHY_JSON,
    RUN_MANIFEST,
    SAT_SOD_VALIDATION,
    TENSOR_BUSINESS_ROLE_REPORT,
    TX_EMBEDDINGS,
    USER_ROLE_ASSIGNMENT,
)
from src.data_contracts import validate_outputs
from src.f1_data_loader.grc_catalog import (
    GRCCatalogCompiler,
    GRCFunctionalRiskEvaluator,
    load_grc_catalog,
    save_grc_catalog,
)
from src.f1_data_loader.canonical_tcode_resolver import CanonicalTCodeResolver
from src.f2_analyzer.process_miner import ProcessMiner, resolve_process_miner_backend
from src.f2_analyzer.process_miner_core_fallback import build_markov_support as build_markov_support_fallback
from src.f2_analyzer.time_series import TimeSeriesAnalyzer
from src.f3_miner.pattern_miner import TransactionMiner
from src.f5_optimizer.multi_objective_optimizer import MOEADRoleOptimizer
from src.f6_hierarchy.graph_builder import EmpiricalGraphBuilder
from src.f6_hierarchy.hierarchy_lattice_builder import HierarchyLatticeBuilder
from src.f7_enrichment.boolean_factor_role_builder import BooleanFactorRoleBuilder
from src.f7_enrichment.business_role_tensor_builder import BusinessRoleTensorBuilder
from src.f7_enrichment.nomenclature_engine import NomenclatureEngine
from src.f7_enrichment.sat_sod_validator import TensorSoDValidator
from src.f8_exporter.output_manager import cleanup_legacy_outputs, persist_run_manifest
from src.f8_exporter.sap_csv_formatter import SAPCSVExportFormatter


def _sample_trt() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"User": "U1", "TCODE": "ME21N", "Periodo": 1, "_row_idx": 0},
            {"User": "U1", "TCODE": "ME22N", "Periodo": 1, "_row_idx": 1},
            {"User": "U1", "TCODE": "MIRO", "Periodo": 1, "_row_idx": 2},
            {"User": "U2", "TCODE": "ME21N", "Periodo": 1, "_row_idx": 3},
            {"User": "U2", "TCODE": "ME22N", "Periodo": 1, "_row_idx": 4},
            {"User": "U2", "TCODE": "MIGO", "Periodo": 1, "_row_idx": 5},
            {"User": "U3", "TCODE": "FB01", "Periodo": 1, "_row_idx": 6},
            {"User": "U3", "TCODE": "FBL1N", "Periodo": 1, "_row_idx": 7},
        ]
    )


def _build_test_catalog(tmp_path):
    (tmp_path / "func_action.csv").write_text(
        "ID de función,Acción,Activo\n"
        "F_PAY,ME21N,X\n"
        "F_PAY,ME22N,X\n"
        "F_POST,MIRO,X\n"
        "F_POST,FB01,X\n",
        encoding="utf-8",
    )
    (tmp_path / "risk_function.csv").write_text(
        "ID de riesgo de acceso,ID de función\n"
        "RISK_PAY,F_PAY\n"
        "RISK_PAY,F_POST\n",
        encoding="utf-8",
    )
    (tmp_path / "functions.csv").write_text(
        "ID de función,Descripción,Proc.empresarial\n"
        "F_PAY,Payment setup,MM\n"
        "F_POST,Posting,FI\n",
        encoding="utf-8",
    )
    (tmp_path / "risks.csv").write_text(
        "ID de riesgo de acceso,Activo,Descripción,Niv.riesgo,Proc.empresarial\n"
        "RISK_PAY,X,Payment conflict,1,FI\n",
        encoding="utf-8",
    )
    compiler = GRCCatalogCompiler(read_csv=lambda filename: pd.read_csv(tmp_path / filename))
    catalog = compiler.compile(
        {
            "grc_function_action": "func_action.csv",
            "grc_risk_function": "risk_function.csv",
            "grc_functions": "functions.csv",
            "grc_risks": "risks.csv",
        }
    )
    return catalog


def _write_json(path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _build_minimal_output_bundle(tmp_path) -> None:
    json_payloads = {
        Path(CHECKPOINT_CLASSIFICATION).name: {"core": [], "seasonal": [], "noise": {}},
        Path(CHECKPOINT_SEMANTIC_LINKS).name: {"semantic_links": [], "workflow_atoms": [], "process_model_summary": {}},
        Path(CHECKPOINT_COMPLIANCE).name: {},
        Path(NON_TCODE_EXECUTIONS).name: [],
        Path(TCODE_CANONICALIZATION_REPORT).name: {"tcode_alias_map": {}, "distinct_aliases_collapsed": 0},
        Path(DICT_SU24).name: {},
        Path(DICT_EMPIRICAL_ORG).name: {},
        Path(ROLE_USER_MAP).name: {
            "role_user_map": {"ROLE_CHILD": ["U1"]},
            "role_tcodes": {"ROLE_CHILD": ["ME21N"]},
            "role_module": {"ROLE_CHILD": "MM"},
            "atomicity_score": {"ROLE_CHILD": 1.0},
            "internal_trace_ref": {"ROLE_CHILD": "trace"},
            "coverage_report": {},
        },
        Path(TX_EMBEDDINGS).name: {},
        Path(MINING_DIAGNOSTICS).name: {"coverage_gaps": [], "community_memberships": {}, "tensor_factors": {}, "optimizer_trace": {}},
        Path(ATOMIC_ROLE_CATALOG).name: [],
        Path(SAT_SOD_VALIDATION).name: {"users": {"U1": {"status": "sat"}}, "sat_pass_rate": 1.0},
        Path(ROLES_HIERARCHY_JSON).name: [],
        Path(USER_ROLE_ASSIGNMENT).name: {
            "assignment_model": "business_role_first",
            "user_business_role_map": {"U1": ["PT_0001", "CP_0001"]},
            "user_composite_role_map": {"U1": ["CP_0001"]},
            "composite_role_components": {"CP_0001": ["ROLE_CHILD"]},
            "business_role_components": {
                "PT_0001": [
                    {"component_type": "composite", "component_id": "CP_0001", "source": "cp_tensor", "weight": 1.0, "is_exception": False}
                ]
            },
            "user_business_exceptions": {"U1": ["CP_0001"]},
            "user_simple_exceptions": {"U1": []},
            "user_direct_role_map": {"U1": ["ROLE_CHILD"]},
            "role_user_map": {"ROLE_CHILD": ["U1"]},
            "role_tcodes": {"ROLE_CHILD": ["ME21N"]},
            "role_ancestor_map": {"ROLE_CHILD": ["ROLE_MASTER"]},
            "sat_validation_ref": Path(SAT_SOD_VALIDATION).name,
            "coverage_report": {},
        },
        Path(BENCHMARK_REPORT).name: {"quality_metrics": {}},
        Path(ICEBERG_PRUNING_REPORT).name: [],
        Path(COMPOSITE_ROLES_JSON).name: {"items": [{"composite_role_id": "CP_0001", "component_roles": ["ROLE_CHILD"]}]},
        Path(BUSINESS_ROLES_JSON).name: {
            "items": [
                {
                    "business_role_id": "PT_0001",
                    "component_items": [
                        {"component_type": "composite", "component_id": "CP_0001", "source": "cp_tensor", "weight": 1.0, "is_exception": False}
                    ],
                }
            ]
        },
        Path(BMF_FACTORIZATION_REPORT).name: {"selected_rank": 1, "mdl_score": 1.0},
        Path(TENSOR_BUSINESS_ROLE_REPORT).name: {"selected_rank": 1},
        Path(NOMENCLATURE_REGISTRY_JSON).name: {
            "aliases": {
                "ROLE_MASTER": "REP:XP8:MM:M:S:MMM:ABC1234567",
                "ROLE_CHILD": "REP:XP8:MM:V:D:MMM:DEF1234567",
                "CP_0001": "CP:REP:XP8:ABC123456789",
                "PT_0001": "PT:REP:XP8:XYZ123456789",
            },
            "reverse_aliases": {
                "REP:XP8:MM:M:S:MMM:ABC1234567": "ROLE_MASTER",
                "REP:XP8:MM:V:D:MMM:DEF1234567": "ROLE_CHILD",
                "CP:REP:XP8:ABC123456789": "CP_0001",
                "PT:REP:XP8:XYZ123456789": "PT_0001",
            },
            "registry": [
                {
                    "old_id": "ROLE_MASTER",
                    "new_id": "REP:XP8:MM:M:S:MMM:ABC1234567",
                    "role_kind": "master",
                    "module": "MM",
                    "export_scope": "sap_authorization",
                },
                {
                    "old_id": "ROLE_CHILD",
                    "new_id": "REP:XP8:MM:V:D:MMM:DEF1234567",
                    "role_kind": "derived",
                    "module": "MM",
                    "export_scope": "sap_authorization",
                },
                {
                    "old_id": "CP_0001",
                    "new_id": "CP:REP:XP8:ABC123456789",
                    "role_kind": "composite",
                    "module": "MM",
                    "export_scope": "sap_authorization",
                },
                {
                    "old_id": "PT_0001",
                    "new_id": "PT:REP:XP8:XYZ123456789",
                    "role_kind": "business_role",
                    "module": "MM",
                    "export_scope": "sap_authorization",
                },
            ],
            "patterns": {
                "simple_derived": "AAA:XXXX:MM:M/V:S/D:SBB:NNZZZZZZZZ",
                "composite": "CP:AAA:XXXX:NNZZZZZZZZZZ",
                "business_role": "PT:AAA:XXXX:NNZZZZZZZZZZ",
            },
        },
        Path(GRC_CATALOG_JSON).name: {"risk_ids": [], "function_ids": [], "tx_codes": []},
        Path(RUN_MANIFEST).name: {"run": {"pipeline_release": "production"}, "artifacts": []},
    }
    for name, payload in json_payloads.items():
        _write_json(tmp_path / name, payload)

    formatter = SAPCSVExportFormatter(data_dir=str(tmp_path))
    formatter.write_agr_1251_base(
        pd.DataFrame([{"AGR_NAME": "ROLE_CHILD", "OBJECT": "S_TCODE", "FIELD": "TCD", "LOW": "ME21N", "HIGH": ""}]),
        str(tmp_path / "NEW_AGR_1251_BASE.csv"),
    )
    formatter.write_agr_define(
        pd.DataFrame([{"AGR_NAME": "ROLE_CHILD", "PARENT_AGR": "ROLE_MASTER"}]),
        str(tmp_path / "NEW_AGR_DEFINE.csv"),
    )
    formatter.write_agr_1252(
        pd.DataFrame([{"AGR_NAME": "ROLE_CHILD", "ORG_LEVEL": "BUKRS", "LOW": "1000"}]),
        str(tmp_path / "NEW_AGR_1252.csv"),
    )
    formatter.write_agr_users(
        pd.DataFrame([{"AGR_NAME": "ROLE_CHILD", "UNAME": "U1"}]),
        str(tmp_path / "NEW_AGR_USERS_DERIVED_TECH.csv"),
    )
    formatter.write_agr_users(
        pd.DataFrame([{"AGR_NAME": "PT_0001", "UNAME": "U1", "SOURCE": "business_role_first"}]),
        str(tmp_path / Path(AGR_USERS).name),
    )
    formatter.write_agr_agrs(
        pd.DataFrame([{"AGR_NAME": "CP_0001", "CHILD_AGR": "ROLE_CHILD"}]),
        str(tmp_path / Path(AGR_AGRS).name),
    )
    formatter.write_business_roles(
        pd.DataFrame(
            [
                {
                    "BUSINESS_ROLE": "PT_0001",
                    "COMPONENT_TYPE": "composite",
                    "COMPONENT_ID": "CP_0001",
                    "SOURCE": "cp_tensor",
                    "WEIGHT": "1.0",
                    "IS_EXCEPTION": "",
                }
            ]
        ),
        str(tmp_path / Path(BUSINESS_ROLES_CSV).name),
    )
    formatter.write_non_tran_executions(
        [{"user": "U1", "raw_identifier": "SAPLTEST", "periodo": 1, "task_type": "DIALOG", "descripcion": "TEST", "steps": 1, "reason": "not_r3tr_tran"}],
        str(tmp_path / Path(AGR_NON_TRAN).name),
    )


def test_process_miner_builds_workflow_atoms():
    miner = ProcessMiner(prob_threshold=0.5, min_support=1)
    payload = miner.build_workflow_atoms(_sample_trt(), {"runtime": {"thresholds": {"embedding_dim": 128}}})

    assert payload["workflow_atoms"]
    assert payload["semantic_links"]
    assert payload["process_model_summary"]["workflow_atoms"] >= 1
    assert payload["process_model_summary"]["algorithm"] == "heuristic_markov"
    assert payload["process_model_summary"]["backend"] in {"python", "cython"}


def test_nomenclature_engine_supports_backend_role_kinds():
    payload = NomenclatureEngine().assign(
        tree_view=[
            {
                "role_id": "ROLE_MASTER",
                "derivatives": [{"role_id": "ROLE_CHILD", "derivatives": []}],
            }
        ],
        role_module_map={"ROLE_MASTER": "MM"},
        composite_roles=[{"composite_role_id": "COMP_0001", "module": "MM"}],
        business_roles=[{"business_role_id": "PT_0001", "dominant_masters": ["ROLE_MASTER"]}],
        cfg={"nomenclature": {"company_code": "REP", "system_code": "XP8"}},
    )

    assert {item["role_kind"] for item in payload["registry"]} == {"master", "derived", "composite", "business_role"}
    assert {item["export_scope"] for item in payload["registry"]} == {"sap_authorization"}
    assert payload["aliases"]["COMP_0001"].startswith("CP:")
    assert payload["aliases"]["PT_0001"].startswith("PT:")


def test_time_series_builds_embeddings():
    analyzer = TimeSeriesAnalyzer()
    payload = analyzer.build_graph_embeddings(_sample_trt(), {"runtime": {"thresholds": {"embedding_dim": 64}}})

    assert payload["tx_embeddings"]
    assert payload["algorithm"] == "sppmi_svd"
    first = next(iter(payload["tx_embeddings"].values()))
    assert len(first["vector"]) == 64
    assert "module" in first


def test_process_miner_core_parity():
    tx_ids = np.asarray([0, 1, 2, 0, 1, 3], dtype=np.int32)
    case_offsets = np.asarray([0, 3, 6], dtype=np.int32)
    fallback_matrix, fallback_support = build_markov_support_fallback(tx_ids, case_offsets, 4)

    if importlib.util.find_spec("src.f2_analyzer.process_miner_core") is None:
        pytest.skip("Cython process miner extension not built")

    from src.f2_analyzer.process_miner_core import build_markov_support as build_markov_support_native

    native_matrix, native_support = build_markov_support_native(tx_ids, case_offsets, 4)
    assert np.array_equal(native_matrix, fallback_matrix)
    assert np.array_equal(native_support, fallback_support)


def test_process_miner_native_mode_guard(monkeypatch):
    monkeypatch.setenv("SAP_NATIVE_REQUIRED", "1")
    if importlib.util.find_spec("src.f2_analyzer.process_miner_core") is None:
        with pytest.raises(RuntimeError):
            resolve_process_miner_backend({"native_extensions": {"mode": "required"}})
    else:
        backend, _ = resolve_process_miner_backend({"native_extensions": {"mode": "required"}})
        assert backend == "cython"


def test_runtime_readiness_script():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    result = subprocess.run(
        [sys.executable, "scripts/check_runtime_readiness.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (result.stdout + "\n" + result.stderr).strip()
    assert "runtime_readiness=ok" in result.stdout


def test_validate_outputs_rejects_deprecated_fiori_artifact(tmp_path):
    _build_minimal_output_bundle(tmp_path)
    _write_json(tmp_path / "fiori_topology.json", {"spaces": []})

    with pytest.raises(ValueError, match="Unsupported output emitted: fiori_topology.json"):
        validate_outputs(output_dir=str(tmp_path))


def test_cleanup_legacy_outputs_purges_csv_exports_and_versioned_files(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "csv_exports").mkdir()
    _write_json(output_dir / "benchmark_report_v3.json", {"legacy": True})
    _write_json(output_dir / "roles_hierarchy_flat.json", {"legacy": True})

    cleanup_legacy_outputs(output_dir=str(output_dir))

    assert not (output_dir / "csv_exports").exists()
    assert not (output_dir / "benchmark_report_v3.json").exists()
    assert not (output_dir / "roles_hierarchy_flat.json").exists()


def test_run_manifest_is_agent_ready(tmp_path):
    _build_minimal_output_bundle(tmp_path)
    report = {"quality_metrics": {"coverage": 0.95, "sat_pass_rate": 1.0}}

    manifest = persist_run_manifest(
        report=report,
        client_config={"client_name": "default", "files": {"trt": "TRT.csv"}},
        output_dir=str(tmp_path),
        manifest_path=str(tmp_path / Path(RUN_MANIFEST).name),
        run_id="run-test",
    )

    assert manifest["run"]["pipeline_release"] == "production"
    assert manifest["retrieval_guide"]["read_first"] == "benchmark_report.json"
    assert any(item["artifact_id"] == "user_role_assignment" for item in manifest["artifacts"])


def test_pattern_miner_emits_memberships_and_tensor_factors():
    miner = TransactionMiner(min_support=0.1, min_transactions_per_role=2, seed=7)
    m_tx = {
        "U1": {"ME21N", "ME22N", "MIRO"},
        "U2": {"ME21N", "ME22N", "MIGO"},
        "U3": {"FB01", "FBL1N"},
    }
    empirical_org = {
        "U1": {"BUKRS": ["1000"], "WERKS": ["A001"], "EKORG": ["P001"]},
        "U2": {"BUKRS": ["1000"], "WERKS": ["A001"], "EKORG": ["P001"]},
        "U3": {"BUKRS": ["2000"], "WERKS": ["B001"], "EKORG": ["P002"]},
    }
    candidates, meta = miner.mine_candidates(
        m_tx=m_tx,
        empirical_org_data=empirical_org,
        workflow_atoms=[{"atom_id": "WF_ATOM_0001", "transactions": ["ME21N", "ME22N"]}],
        tcode_module_map={"ME21N": "MM", "ME22N": "MM", "MIRO": "MM", "MIGO": "MM", "FB01": "FI", "FBL1N": "FI"},
        cfg={"rules": {"org_level_order": ["BUKRS", "WERKS", "EKORG"]}, "runtime": {"thresholds": {"cp_rank": 2, "bigclam_communities": 2}}},
    )

    assert candidates
    assert meta["community_memberships"]["users"]
    assert meta["tensor_factors"]["users"] == ["U1", "U2", "U3"]
    assert meta["candidate_blueprints"]


def test_harmonic_org_builder_predicts_without_tbd():
    builder = EmpiricalGraphBuilder()
    graph_data = builder.build_topology(
        df_1251_base=pd.DataFrame([{"AGR_NAME": "ROLE_MM", "LOW": "$BUKRS"}]),
        role_user_payload={
            "role_user_map": {"ROLE_MM": ["U1", "U2"]},
            "role_tcodes": {"ROLE_MM": ["ME21N", "ME22N"]},
        },
        empirical_org_data={"U1": {"BUKRS": ["1000"], "WERKS": ["W1"]}},
        tx_embeddings={"tx_embeddings": {}},
        cfg={
            "rules": {"org_level_order": ["BUKRS", "WERKS"]},
            "runtime": {
                "thresholds": {
                    "org_inference_k_neighbors": 4,
                    "org_inference_min_similarity": 0.0,
                    "org_inference_confidence_threshold": 0.1,
                    "org_inference_relaxed_confidence_threshold": 0.05,
                    "org_inference_margin_threshold": 0.0,
                }
            },
        },
    )

    prediction = graph_data["predictions"]["U2"]["BUKRS"]
    assert prediction["values"] == ["1000"]
    assert prediction["source"] == "harmonic_propagation"


def test_grc_catalog_compiler_persists_and_loads(tmp_path):
    catalog = _build_test_catalog(tmp_path)
    npz_path = tmp_path / "grc_catalog_test.npz"
    json_path = tmp_path / "grc_catalog_test.json"
    save_grc_catalog(catalog, npz_path, json_path)
    loaded = load_grc_catalog(npz_path, json_path)

    assert loaded.tx_codes == ["FB01", "ME21N", "ME22N", "MIRO"]
    assert loaded.function_ids == ["F_PAY", "F_POST"]
    assert loaded.risk_ids == ["RISK_PAY"]
    assert loaded.risk_functions["RISK_PAY"] == ["F_PAY", "F_POST"]
    assert loaded.intrinsic_risk_ids_from_txs({"ME21N", "MIRO"}) == ["RISK_PAY"]


def test_moead_optimizer_blocks_intrinsic_grc_role(tmp_path):
    catalog = _build_test_catalog(tmp_path)
    evaluator = GRCFunctionalRiskEvaluator(catalog)
    optimizer = MOEADRoleOptimizer(seed=5)
    final_roles, _, _, _, _, atomic_catalog, _ = optimizer.optimize(
        m_tx={"U1": {"ME21N"}, "U2": {"MIRO"}},
        candidates=[{"ME21N", "MIRO"}, {"ME21N"}, {"MIRO"}],
        tcode_module_map={"ME21N": "MM", "MIRO": "FI"},
        classification={"candidate_blueprints": []},
        semantic_links=[],
        community_labels={},
        client_config={"thresholds": {"nsga_min_coverage_ratio": 1.0}, "runtime": {"thresholds": {"moead_population": 12, "moead_generations": 8, "moead_neighbors": 3}}},
        grc_evaluator=evaluator,
    )

    assert final_roles
    assert all(set(txs) != {"ME21N", "MIRO"} for txs in final_roles.values())
    assert all(not item.get("grc_intrinsic_risks") for item in atomic_catalog)


def test_sat_validator_detects_unsat_and_memoizes(tmp_path):
    catalog = _build_test_catalog(tmp_path)
    validator = TensorSoDValidator(catalog=catalog)
    payload = validator.validate(
        user_direct_role_map={"U1": ["ROLE_A", "ROLE_B"], "U2": ["ROLE_A", "ROLE_B"]},
        role_tcodes={"ROLE_A": ["ME21N"], "ROLE_B": ["MIRO"]},
        role_org_map={
            "ROLE_A": {"BUKRS": ["1000"], "WERKS": ["W1"]},
            "ROLE_B": {"BUKRS": ["1000"], "WERKS": ["W1"]},
        },
        su24_dict={
            "ME21N": {"M_BEST_BSA": [{"FIELD": "ACTVT", "LOW": "01", "HIGH": ""}]},
            "MIRO": {"M_RECH_WRK": [{"FIELD": "ACTVT", "LOW": "02", "HIGH": ""}]},
        },
        client_config={"rules": {"org_level_order": ["BUKRS", "WERKS", "EKORG"]}},
    )

    assert payload["users"]["U1"]["status"] == "unsat"
    assert payload["solver"] == "boolean_tensor"
    assert payload["equivalence_classes"] == 1
    assert payload["solver_calls"] == 1


def test_sat_validator_mitigates_read_only(tmp_path):
    catalog = _build_test_catalog(tmp_path)
    validator = TensorSoDValidator(catalog=catalog)
    payload = validator.validate(
        user_direct_role_map={"U1": ["ROLE_A", "ROLE_B"]},
        role_tcodes={"ROLE_A": ["ME21N"], "ROLE_B": ["MIRO"]},
        role_org_map={
            "ROLE_A": {"BUKRS": ["1000"], "WERKS": ["W1"]},
            "ROLE_B": {"BUKRS": ["1000"], "WERKS": ["W1"]},
        },
        su24_dict={
            "ME21N": {"M_BEST_BSA": [{"FIELD": "ACTVT", "LOW": "03", "HIGH": ""}]},
            "MIRO": {"M_RECH_WRK": [{"FIELD": "ACTVT", "LOW": "02", "HIGH": ""}]},
        },
        client_config={"rules": {"org_level_order": ["BUKRS", "WERKS", "EKORG"]}},
    )

    assert payload["users"]["U1"]["status"] == "sat"


def test_hierarchy_builder_keeps_unsafe_leaf(tmp_path):
    catalog = _build_test_catalog(tmp_path)
    evaluator = GRCFunctionalRiskEvaluator(catalog)
    builder = HierarchyLatticeBuilder()
    graph_data = {
        "NEW_AGR_DEFINE": pd.DataFrame(
            [
                {"AGR_NAME": "ROLE_A_D1", "PARENT_AGR": "ROLE_A"},
                {"AGR_NAME": "ROLE_A_D2", "PARENT_AGR": "ROLE_A_D1"},
                {"AGR_NAME": "ROLE_B_D1", "PARENT_AGR": "ROLE_B"},
                {"AGR_NAME": "ROLE_B_D2", "PARENT_AGR": "ROLE_B_D1"},
            ]
        ),
        "NEW_AGR_1252": pd.DataFrame(
            [
                {"AGR_NAME": "ROLE_A_D1", "ORG_LEVEL": "BUKRS", "LOW": "1000", "CONFIDENCE": 0.9},
                {"AGR_NAME": "ROLE_A_D2", "ORG_LEVEL": "BUKRS", "LOW": "1000", "CONFIDENCE": 0.9},
                {"AGR_NAME": "ROLE_A_D2", "ORG_LEVEL": "WERKS", "LOW": "W1", "CONFIDENCE": 0.9},
                {"AGR_NAME": "ROLE_B_D1", "ORG_LEVEL": "BUKRS", "LOW": "1000", "CONFIDENCE": 0.9},
                {"AGR_NAME": "ROLE_B_D2", "ORG_LEVEL": "BUKRS", "LOW": "1000", "CONFIDENCE": 0.9},
                {"AGR_NAME": "ROLE_B_D2", "ORG_LEVEL": "WERKS", "LOW": "W1", "CONFIDENCE": 0.9},
            ]
        ),
        "NEW_AGR_USERS_DERIVED_TECH": pd.DataFrame(
            [
                {"AGR_NAME": "ROLE_A_D2", "UNAME": "U1"},
                {"AGR_NAME": "ROLE_B_D2", "UNAME": "U1"},
            ]
        ),
        "role_user_map": {"ROLE_A": ["U1", "U2"], "ROLE_B": ["U1", "U2"]},
        "role_tcodes": {
            "ROLE_A": ["ME21N"],
            "ROLE_A_D1": ["ME21N"],
            "ROLE_A_D2": ["ME21N"],
            "ROLE_B": ["MIRO"],
            "ROLE_B_D1": ["MIRO"],
            "ROLE_B_D2": ["MIRO"],
        },
    }

    built = builder.build_hierarchy(
        graph_data=graph_data,
        org_level_order=["BUKRS", "WERKS"],
        runtime_cfg={"thresholds": {"iceberg_min_support_abs": 2, "iceberg_min_support_ratio": 0.01, "iceberg_exception_support_abs": 0, "iceberg_safe_over_ratio_cap": 0.10}},
        grc_evaluator=evaluator,
        su24_dict={
            "ME21N": {"M_BEST_BSA": [{"FIELD": "ACTVT", "LOW": "01", "HIGH": ""}]},
            "MIRO": {"M_RECH_WRK": [{"FIELD": "ACTVT", "LOW": "02", "HIGH": ""}]},
        },
        user_actual_tcodes={"U1": ["ME21N", "MIRO"]},
    )

    assert "ROLE_A_D2" not in built["role_remap"]
    assert any(item["reason"] == "grc_unsat_after_collapse" for item in built["iceberg_preserved_exceptions"])


def test_canonical_tcode_resolver_collapses_aliases(tmp_path):
    (tmp_path / "tcode_equivalences.csv").write_text(
        "alias,canonical\n"
        "ZFB01,FB01\n"
        "ZME21N,ME21N\n",
        encoding="utf-8",
    )
    resolver = CanonicalTCodeResolver(read_csv=lambda filename: pd.read_csv(tmp_path / filename))
    alias_map, report = resolver.resolve(
        ["FB01", "ZFB01", "ME21N", "ZME21N"],
        {"files": {"tcode_equivalences": "tcode_equivalences.csv", "tstc": ""}, "rules": {"tcode_equivalences": {}}},
    )
    assert alias_map["ZFB01"] == "FB01"
    assert alias_map["ZME21N"] == "ME21N"
    assert report["distinct_aliases_collapsed"] == 2


def test_boolean_factor_builder_builds_overlapping_composites():
    builder = BooleanFactorRoleBuilder(seed=7)
    payload = builder.build_composite_roles(
        user_direct_role_map={
            "U1": ["R1", "R2", "R3"],
            "U2": ["R1", "R2", "R4"],
            "U3": ["R1", "R2", "R5"],
            "U4": ["R3", "R4"],
            "U5": ["R3", "R4", "R5"],
        },
        role_module_map={"R1": "MM", "R2": "MM", "R3": "MM", "R4": "MM", "R5": "FI"},
        cfg={
            "runtime": {
                "thresholds": {
                    "bmf_min_rank": 1,
                    "bmf_max_rank": 6,
                    "bmf_target_min_rank": 2,
                    "bmf_target_max_rank": 4,
                    "bmf_role_support_ratio": 0.4,
                    "bmf_user_coverage_ratio": 0.4,
                }
            }
        },
    )
    assert payload["composite_roles"]
    role_sets = [set(item["component_roles"]) for item in payload["composite_roles"]]
    assert {"R1", "R2"} in role_sets
    assert {"R3", "R4"} in role_sets
    assert payload["user_composite_role_map"]["U1"][0].startswith("COMP_BMF_")
    assert payload["factorization_report"]["selected_rank"] >= 2
    assert payload["factorization_report"]["candidate_bank_size"] >= payload["factorization_report"]["selected_rank"]
    assert payload["factorization_report"]["target_rank_range"] == [2, 4]
    assert payload["factorization_report"]["reconstruction_coverage"] > 0.0


def test_business_role_tensor_builder_exports_pt_plus_extras():
    builder = BusinessRoleTensorBuilder(seed=7)
    df_1252 = pd.DataFrame(
        [
            {"AGR_NAME": "R1_D", "ORG_LEVEL": "BUKRS", "LOW": "1000"},
            {"AGR_NAME": "R2_D", "ORG_LEVEL": "BUKRS", "LOW": "1000"},
            {"AGR_NAME": "R3_D", "ORG_LEVEL": "BUKRS", "LOW": "1000"},
            {"AGR_NAME": "R4_D", "ORG_LEVEL": "BUKRS", "LOW": "2000"},
        ]
    )
    payload = builder.build_business_roles(
        user_direct_role_map={
            "U1": ["R1_D", "R2_D", "R3_D"],
            "U2": ["R1_D", "R2_D"],
            "U3": ["R4_D"],
        },
        user_composite_role_map={"U1": ["COMP_BMF_0001"], "U2": ["COMP_BMF_0001"], "U3": ["COMP_BMF_0002"]},
        composite_role_components={"COMP_BMF_0001": ["R1_D", "R2_D"], "COMP_BMF_0002": ["R4_D"]},
        role_ancestor_map={"R1_D": ["M1"], "R2_D": ["M1"], "R3_D": ["M2"], "R4_D": ["M3"]},
        df_1252=df_1252,
        role_module_map={"R1_D": "MM", "R2_D": "MM", "R3_D": "FI", "R4_D": "SD", "M1": "MM", "M2": "FI", "M3": "SD"},
        cfg={
            "runtime": {
                "thresholds": {
                    "tensor_business_min_rank": 1,
                    "tensor_business_max_rank": 4,
                    "tensor_business_pt_min_gain": 1,
                    "tensor_business_user_threshold": 0.0,
                    "tensor_business_master_threshold": 0.0,
                    "tensor_business_org_threshold": 0.0,
                    "tensor_business_min_users": 1,
                    "tensor_business_min_masters": 1,
                    "tensor_business_min_orgs": 1,
                    "tensor_business_component_support_ratio": 0.5,
                    "tensor_business_min_component_support_users": 1,
                    "tensor_business_user_mass": 0.8,
                    "tensor_business_master_mass": 0.85,
                    "tensor_business_org_mass": 0.85,
                }
            }
        },
    )

    assert payload["business_roles"]
    assigned_pts = [role for role in payload["user_business_role_map"]["U1"] if str(role).startswith("BUSROLE_")]
    assert assigned_pts
    assert payload["tensor_report"]["rank_floor"] >= 4
    assert "candidate_scores" in payload["tensor_report"]
    has_composite_component = any(
        str(item.get("component_type", "")) == "composite"
        for business_role in payload["business_roles"]
        for item in business_role.get("component_items", [])
    )
    has_external_exception = bool(payload["user_business_exceptions"].get("U1", []))
    assert has_composite_component or has_external_exception


def test_business_role_tensor_builder_exact_subset_cover_prefers_composite():
    builder = BusinessRoleTensorBuilder(seed=7)
    payload = builder.compress_pt_components_with_composites(
        component_items=[
            {"component_type": "simple", "component_id": "R1", "weight": 0.9, "is_exception": False, "source": "cp_tensor"},
            {"component_type": "simple", "component_id": "R2", "weight": 0.8, "is_exception": False, "source": "cp_tensor"},
            {"component_type": "simple", "component_id": "R3", "weight": 0.4, "is_exception": False, "source": "cp_tensor"},
        ],
        composite_role_components={
            "CP_A": ["R1", "R2"],
            "CP_B": ["R2", "R3", "R4"],
        },
        role_module_map={"R1": "FI", "R2": "FI", "R3": "FI"},
        role_master_map={"R1": "M1", "R2": "M1", "R3": "M1"},
        cfg={"runtime": {"thresholds": {"pt_cover_min_roles_per_composite": 2}}},
    )
    compressed = payload["compressed_items"]
    assert any(str(item.get("component_id")) == "CP_A" and str(item.get("component_type")) == "composite" for item in compressed)
    assert not any(str(item.get("component_id")) == "CP_B" for item in compressed)
    assert any(str(item.get("component_id")) == "R3" and str(item.get("component_type")) == "simple" for item in compressed)


def test_business_role_tensor_builder_rejects_partial_overlap_for_user_extras():
    builder = BusinessRoleTensorBuilder(seed=7)
    selected = builder._greedy_cover_with_composites(
        remaining_roles={"R1", "R2"},
        available_composites=["CP_A", "CP_B"],
        composite_role_components={
            "CP_A": ["R1", "R2", "R3"],
            "CP_B": ["R1", "R2"],
        },
        role_weight_map={"R1": 1.0, "R2": 1.0},
        min_cover_roles=2,
    )
    assert selected == ["CP_B"]
