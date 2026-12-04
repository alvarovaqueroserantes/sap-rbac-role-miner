from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.config import GRC_CATALOG_JSON, GRC_CATALOG_NPZ
from src.f1_data_loader.grc_catalog import GRCCatalog, GRCFunctionalRiskEvaluator, load_grc_catalog


class TensorSoDValidator:
    """
    Valida asignaciones directas usuario->hojas contra el catálogo GRC corporativo
    mediante álgebra booleana sobre matrices dispersas y firmas organizativas.
    """

    def __init__(self, catalog: GRCCatalog | None = None):
        self.catalog = catalog

    def _catalog(self) -> GRCCatalog:
        if self.catalog is None:
            self.catalog = load_grc_catalog(GRC_CATALOG_NPZ, GRC_CATALOG_JSON)
        return self.catalog

    def _build_clauses(self) -> List[Dict[str, Any]]:
        catalog = self._catalog()
        clauses: List[Dict[str, Any]] = []
        for risk_id in catalog.risk_ids:
            clauses.append(
                {
                    "clause_id": str(risk_id),
                    "risk_id": str(risk_id),
                    "positive": [],
                    "negative": list(catalog.risk_functions_by_id(risk_id)),
                    "source": "grc_cnf",
                }
            )
        return clauses

    def validate(
        self,
        user_direct_role_map: Dict[str, List[str]],
        role_tcodes: Dict[str, Sequence[str]],
        role_org_map: Mapping[str, Mapping[str, Sequence[str]]],
        su24_dict: Mapping[str, Any],
        user_actual_tcodes: Mapping[str, Sequence[str]] | None = None,
        client_config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = client_config or {}
        evaluator = GRCFunctionalRiskEvaluator(
            catalog=self._catalog(),
            org_level_order=cfg.get("rules", {}).get("org_level_order", ["BUKRS", "WERKS", "EKORG"]),
        )
        clauses = self._build_clauses()

        signature_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        user_results: Dict[str, Any] = {}
        sat_users = 0
        for user, roles in sorted(user_direct_role_map.items()):
            signature = tuple(sorted({str(role) for role in roles if str(role)}))
            if signature not in signature_cache:
                signature_cache[signature] = evaluator.evaluate_assignment(
                    roles=signature,
                    role_tcodes=role_tcodes,
                    role_org_map=role_org_map,
                    su24_dict=su24_dict,
                    user_actual_tcodes=(user_actual_tcodes or {}).get(str(user), []),
                )
            cached = dict(signature_cache[signature])
            if cached.get("status") == "sat":
                sat_users += 1
            user_results[str(user)] = {
                "status": cached.get("status", "unsat"),
                "assigned_roles": list(signature),
                "violated_risks": list(cached.get("violated_risks", [])),
                "violated_clauses": list(cached.get("violated_risks", [])),
                "conflicting_roles": list(cached.get("conflicting_roles", [])),
                "transactions": list(cached.get("transactions", [])),
                "effective_transactions": list(cached.get("effective_transactions", [])),
                "write_transactions": list(cached.get("write_transactions", [])),
                "active_functions": list(cached.get("active_functions", [])),
            }

        return {
            "assignment_model": "direct_leaf",
            "solver": "boolean_tensor",
            "total_users": len(user_direct_role_map),
            "sat_users": int(sat_users),
            "sat_pass_rate": round(float(sat_users / len(user_direct_role_map)), 6) if user_direct_role_map else 1.0,
            "clauses": clauses,
            "equivalence_classes": int(len(signature_cache)),
            "solver_calls": int(len(signature_cache)),
            "users": user_results,
        }


SATSoDValidator = TensorSoDValidator
