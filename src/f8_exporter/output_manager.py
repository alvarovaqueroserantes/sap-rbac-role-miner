from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Dict, List

from src.config import (
    ATOMIC_ROLE_CATALOG,
    BMF_FACTORIZATION_REPORT,
    COMPOSITE_ROLES_JSON,
    BENCHMARK_REPORT,
    BUSINESS_ROLES_CSV,
    BUSINESS_ROLES_JSON,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_SEMANTIC_LINKS,
    DICT_EMPIRICAL_ORG,
    DICT_SU24,
    GRC_CATALOG_JSON,
    ICEBERG_PRUNING_REPORT,
    MINING_DIAGNOSTICS,
    NOMENCLATURE_REGISTRY_JSON,
    NON_TCODE_EXECUTIONS,
    OUTPUT_DIR,
    PIPELINE_RELEASE,
    AGR_AGRS,
    AGR_NON_TRAN,
    AGR_USERS,
    ROLE_USER_MAP,
    ROLES_HIERARCHY_JSON,
    RUN_MANIFEST,
    SAT_SOD_VALIDATION,
    TCODE_CANONICALIZATION_REPORT,
    TENSOR_BUSINESS_ROLE_REPORT,
    TX_EMBEDDINGS,
    USER_ROLE_ASSIGNMENT,
)


ARTIFACT_CATALOG: List[Dict[str, Any]] = [
    {
        "artifact_id": "benchmark",
        "path": Path(BENCHMARK_REPORT).name,
        "category": "governance",
        "description": "KPIs finales y métricas de calidad del run.",
        "retrieval_hint": "Leer primero para conocer coverage, SAT pass rate y TBD ratio.",
    },
    {
        "artifact_id": "classification",
        "path": Path(CHECKPOINT_CLASSIFICATION).name,
        "category": "phase1",
        "description": "Clasificación de transacciones core, seasonal y noise con métricas.",
        "retrieval_hint": "Usar para justificar por qué una transacción entra o sale del universo de minería.",
    },
    {
        "artifact_id": "process_mining",
        "path": Path(CHECKPOINT_SEMANTIC_LINKS).name,
        "category": "phase1",
        "description": "Modelo de process mining con semantic_links, workflow_atoms y resumen Markov.",
        "retrieval_hint": "Usar para explicar dependencias de flujo entre transacciones.",
    },
    {
        "artifact_id": "tx_embeddings",
        "path": Path(TX_EMBEDDINGS).name,
        "category": "phase1",
        "description": "Embeddings continuos de transacciones y vecinos semánticos.",
        "retrieval_hint": "Usar solo si se necesita proximidad semántica entre t-codes.",
    },
    {
        "artifact_id": "compliance",
        "path": Path(CHECKPOINT_COMPLIANCE).name,
        "category": "phase1",
        "description": "Reporte de filtrado normativo y bucket técnico SE16.",
        "retrieval_hint": "Usar para trazabilidad de purgas de compliance.",
    },
    {
        "artifact_id": "non_tcode_executions",
        "path": Path(NON_TCODE_EXECUTIONS).name,
        "category": "phase1",
        "description": "Ejecuciones capturadas en logs que no corresponden a objetos TRAN válidos.",
        "retrieval_hint": "Usar para auditar actividad fuera del árbol transaccional.",
    },
    {
        "artifact_id": "tcode_canonicalization",
        "path": Path(TCODE_CANONICALIZATION_REPORT).name,
        "category": "phase1",
        "description": "Trazabilidad de aliases operativos fusionados a t-codes canónicas.",
        "retrieval_hint": "Usar para justificar fusiones entre transacciones equivalentes.",
    },
    {
        "artifact_id": "su24",
        "path": Path(DICT_SU24).name,
        "category": "reference",
        "description": "Diccionario SU24 consolidado para inyección y validación SoD.",
        "retrieval_hint": "Usar para inspeccionar objetos/autorizaciones por transacción.",
    },
    {
        "artifact_id": "empirical_org",
        "path": Path(DICT_EMPIRICAL_ORG).name,
        "category": "reference",
        "description": "Base empírica de niveles organizativos por usuario.",
        "retrieval_hint": "Usar para evidencias de BUKRS/WERKS/EKORG.",
    },
    {
        "artifact_id": "grc_catalog",
        "path": Path(GRC_CATALOG_JSON).name,
        "category": "reference",
        "description": "Catálogo GRC compilado en representación JSON legible.",
        "retrieval_hint": "Usar para consultar funciones, riesgos y mapeos tx->función.",
    },
    {
        "artifact_id": "mining_diagnostics",
        "path": Path(MINING_DIAGNOSTICS).name,
        "category": "phase2",
        "description": "Diagnóstico consolidado de comunidades, tensor, optimizer y coverage gaps.",
        "retrieval_hint": "Usar para auditoría del optimizador y gaps de cobertura.",
    },
    {
        "artifact_id": "role_user_map",
        "path": Path(ROLE_USER_MAP).name,
        "category": "phase2",
        "description": "Asignación maestro->usuarios y catálogo de transacciones por rol matemático.",
        "retrieval_hint": "Usar para responder qué usuarios pertenecen a cada rol maestro.",
    },
    {
        "artifact_id": "atomic_role_catalog",
        "path": Path(ATOMIC_ROLE_CATALOG).name,
        "category": "phase2",
        "description": "Catálogo atómico de roles candidatos validados por el optimizador.",
        "retrieval_hint": "Usar para consultar atomicidad, módulo y riesgos intrínsecos por rol.",
    },
    {
        "artifact_id": "roles_hierarchy",
        "path": Path(ROLES_HIERARCHY_JSON).name,
        "category": "phase3",
        "description": "Jerarquía final de roles maestros y derivados con org levels.",
        "retrieval_hint": "Usar para navegar la estructura final de backend PFCG.",
    },
    {
        "artifact_id": "user_role_assignment",
        "path": Path(USER_ROLE_ASSIGNMENT).name,
        "category": "phase3",
        "description": "Asignación final negocio y técnica: compuestos, excepciones simples y roles hoja.",
        "retrieval_hint": "Usar para responder qué paquete final recibe cada usuario.",
    },
    {
        "artifact_id": "composite_roles",
        "path": Path(COMPOSITE_ROLES_JSON).name,
        "category": "phase3",
        "description": "Catálogo de roles compuestos funcionales generados por factorización booleana.",
        "retrieval_hint": "Usar para explicar solapamiento y reutilización funcional.",
    },
    {
        "artifact_id": "business_roles",
        "path": Path(BUSINESS_ROLES_JSON).name,
        "category": "phase3",
        "description": "Catálogo de Puestos Tipo generados por factorización tensorial.",
        "retrieval_hint": "Usar para explicar la capa HR/IGA y la asignación final de negocio.",
    },
    {
        "artifact_id": "bmf_factorization",
        "path": Path(BMF_FACTORIZATION_REPORT).name,
        "category": "phase3",
        "description": "Diagnóstico del motor BMF con rango, MDL y cobertura reconstruida.",
        "retrieval_hint": "Usar para justificar el número de roles compuestos.",
    },
    {
        "artifact_id": "tensor_business_roles",
        "path": Path(TENSOR_BUSINESS_ROLE_REPORT).name,
        "category": "phase3",
        "description": "Diagnóstico del motor tensorial CP para Puestos Tipo.",
        "retrieval_hint": "Usar para explicar el rango tensorial y los componentes retenidos.",
    },
    {
        "artifact_id": "sat_sod_validation",
        "path": Path(SAT_SOD_VALIDATION).name,
        "category": "phase3",
        "description": "Resultado de validación booleana tensorial SoD/GRC por usuario y cláusula.",
        "retrieval_hint": "Usar para explicar por qué una asignación es SAT o UNSAT tras expansión efectiva a roles simples.",
    },
    {
        "artifact_id": "iceberg_pruning",
        "path": Path(ICEBERG_PRUNING_REPORT).name,
        "category": "phase3",
        "description": "Decisiones de poda selectiva Iceberg y excepciones preservadas.",
        "retrieval_hint": "Usar para justificar colapsos o excepciones laterales.",
    },
    {
        "artifact_id": "nomenclature",
        "path": Path(NOMENCLATURE_REGISTRY_JSON).name,
        "category": "phase3",
        "description": "Registro canónico de nomenclatura entre ids internos y nombres SAP.",
        "retrieval_hint": "Usar para traducir ids internos a nombres exportables SAP.",
    },
]


DEPRECATED_OUTPUT_NAMES = {
    "semantic_links.json",
    "workflow_atoms.json",
    "process_model_summary.json",
    "tx_core.json",
    "tx_seasonal.json",
    "tx_noise.json",
    "community_memberships.json",
    "tensor_factors.json",
    "optimizer_trace.json",
    "tx_coverage_gaps.json",
    "roles_hierarchy_flat.json",
    "fiori_topology.json",
}

DEPRECATED_OUTPUT_VERSION_RE = re.compile(r".+_v\d+(?:[^/]*)\.(?:json|npz)$")


def _iter_deprecated_output_paths(out: Path):
    for name in sorted(DEPRECATED_OUTPUT_NAMES):
        target = out / name
        if target.exists():
            yield target
    seen = set()
    for target in sorted(out.iterdir()):
        if not target.is_file() or not DEPRECATED_OUTPUT_VERSION_RE.match(target.name):
            continue
        if target.name in seen:
            continue
        seen.add(target.name)
        yield target


def cleanup_legacy_outputs(output_dir: str = OUTPUT_DIR) -> None:
    out = Path(output_dir)
    for target in _iter_deprecated_output_paths(out):
        target.unlink()
    legacy_dirs = [out / "csv_exports"]
    for target in legacy_dirs:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _top_level_keys(payload: Any) -> List[str]:
    if isinstance(payload, dict):
        return sorted(map(str, payload.keys()))
    if isinstance(payload, list):
        return ["items"]
    return []


def persist_run_manifest(
    report: Dict[str, Any],
    client_config: Dict[str, Any],
    output_dir: str = OUTPUT_DIR,
    manifest_path: str = RUN_MANIFEST,
    run_id: str | None = None,
) -> Dict[str, Any]:
    out = Path(output_dir)
    normalized_files = {}
    for key, value in (client_config.get("files", {}) or {}).items():
        if isinstance(value, list):
            normalized_files[key] = [Path(str(item)).name for item in value]
        elif isinstance(value, str):
            normalized_files[key] = Path(value).name
        else:
            normalized_files[key] = value
    artifacts: List[Dict[str, Any]] = []
    for item in ARTIFACT_CATALOG:
        path = out / str(item["path"])
        payload = _load_json(path) if path.suffix == ".json" else None
        artifacts.append(
            {
                "artifact_id": item["artifact_id"],
                "path": path.name,
                "category": item["category"],
                "description": item["description"],
                "retrieval_hint": item["retrieval_hint"],
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "top_level_keys": _top_level_keys(payload),
            }
        )

    manifest = {
        "run": {
            "pipeline_release": PIPELINE_RELEASE,
            "run_id": run_id or "",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ok",
        },
        "summary": {
            "quality_metrics": report.get("quality_metrics", {}),
        },
        "inputs": {
            "client_name": str(client_config.get("client_name", "")),
            "files": normalized_files,
        },
        "artifacts": artifacts,
        "retrieval_guide": {
            "read_first": "benchmark_report.json",
            "roles_master_catalog": "atomic_role_catalog.json",
            "roles_hierarchy": "roles_hierarchy.json",
            "user_assignments": "user_role_assignment.json",
            "sod_validation": "sat_sod_validation.json",
            "sap_exports": [
                "NEW_AGR_1251_BASE.csv",
                "NEW_AGR_DEFINE.csv",
                "NEW_AGR_1252.csv",
                "NEW_AGR_AGRS.csv",
                Path(BUSINESS_ROLES_CSV).name,
                "NEW_AGR_USERS.csv",
                "NEW_AGR_USERS_DERIVED_TECH.csv",
                "NEW_AGR_NON_TRAN.csv",
            ],
        },
        "unsupported_outputs": ["csv_exports/", "*_v<digits>.json", "*_v<digits>.npz", "roles_hierarchy_flat.json", "workflow_atoms.json", "process_model_summary.json", "fiori_topology*.json"],
    }

    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=4, ensure_ascii=False, sort_keys=True)
    return manifest
