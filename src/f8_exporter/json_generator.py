from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from src.config import (
    ATOMIC_ROLE_CATALOG,
    BMF_FACTORIZATION_REPORT,
    BUSINESS_ROLES_JSON,
    COMPOSITE_ROLES_JSON,
    NOMENCLATURE_REGISTRY_JSON,
    NON_TCODE_EXECUTIONS,
    ROLES_HIERARCHY_JSON,
    SAT_SOD_VALIDATION,
    TCODE_CANONICALIZATION_REPORT,
    TENSOR_BUSINESS_ROLE_REPORT,
    USER_ROLE_ASSIGNMENT,
)
from utils.performance import measure_performance


class SemanticPayloadGenerator:
    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _safe_write(path: str, payload: Any) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=4, ensure_ascii=False, sort_keys=True)

    @measure_performance()
    def generate_payload(
        self,
        tree_view: List[Dict[str, Any]],
        flat_view: Dict[str, Any],
        user_role_assignment: Dict[str, Any],
        sat_validation: Dict[str, Any],
        atomic_role_catalog: List[Dict[str, Any]],
        nomenclature_registry: Dict[str, Any] | None = None,
        composite_roles: Dict[str, Any] | None = None,
        business_roles: Dict[str, Any] | None = None,
        bmf_factorization_report: Dict[str, Any] | None = None,
        tensor_business_role_report: Dict[str, Any] | None = None,
        non_tcode_executions: List[Dict[str, Any]] | None = None,
        tcode_canonicalization_report: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        self.logger.info("[F5][PIPELINE] building mixed business/technical data contracts")
        self._safe_write(ROLES_HIERARCHY_JSON, tree_view)
        self._safe_write(USER_ROLE_ASSIGNMENT, user_role_assignment)
        self._safe_write(SAT_SOD_VALIDATION, sat_validation)
        self._safe_write(NOMENCLATURE_REGISTRY_JSON, nomenclature_registry or {})
        self._safe_write(ATOMIC_ROLE_CATALOG, atomic_role_catalog)
        self._safe_write(COMPOSITE_ROLES_JSON, composite_roles or {})
        self._safe_write(BUSINESS_ROLES_JSON, business_roles or {})
        self._safe_write(BMF_FACTORIZATION_REPORT, bmf_factorization_report or {})
        self._safe_write(TENSOR_BUSINESS_ROLE_REPORT, tensor_business_role_report or {})
        self._safe_write(NON_TCODE_EXECUTIONS, non_tcode_executions or [])
        self._safe_write(TCODE_CANONICALIZATION_REPORT, tcode_canonicalization_report or {})
        self.logger.info(
            "[F5][PIPELINE] exported hierarchy_masters=%d flat_nodes=%d direct_users=%d business_users=%d",
            len(tree_view),
            len(flat_view.get("nodes", [])),
            len(user_role_assignment.get("user_direct_role_map", {})),
            len(user_role_assignment.get("user_business_role_map", {})),
        )
        return tree_view
