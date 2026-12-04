from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from utils.performance import measure_performance


class NomenclatureEngine:
    """
    Genera nomenclatura determinista para roles maestros y derivados.
    """

    @staticmethod
    def _h(value: str, n: int = 10) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()[:n]

    @staticmethod
    def _safe(value: str, n: int) -> str:
        sanitized = "".join(ch for ch in str(value).upper() if ch.isalnum())
        if not sanitized:
            sanitized = "X"
        return (sanitized + ("X" * n))[:n]

    def _technical_name(self, role_id: str) -> str:
        return f"SE16_{self._safe(self._h(role_id, 16), 16)}"

    def _composite_name(self, role_id: str, cfg: Dict[str, Any]) -> str:
        company = self._safe(cfg.get("company_code", "AAA"), 3)
        system = self._safe(cfg.get("system_code", "XXXX"), 4)
        nonce = self._safe(self._h(role_id, 12), 12)
        return f"CP:{company}:{system}:{nonce}"

    def _business_role_name(self, role_id: str, cfg: Dict[str, Any]) -> str:
        company = self._safe(cfg.get("company_code", "AAA"), 3)
        system = self._safe(cfg.get("system_code", "XXXX"), 4)
        nonce = self._safe(self._h(role_id, 12), 12)
        return f"PT:{company}:{system}:{nonce}"

    def _simple_name(self, role_id: str, module: str, role_kind: str, cfg: Dict[str, Any]) -> str:
        if str(module).upper() == "TECH_SE16" or str(role_id).upper().startswith("SE16_"):
            return self._technical_name(role_id)
        company = self._safe(cfg.get("company_code", "AAA"), 3)
        system = self._safe(cfg.get("system_code", "XXXX"), 4)
        module_code = self._safe(module, 2)
        maturity = "M" if role_kind == "master" else "V"
        subtype = "S" if role_kind == "master" else "D"
        suffix = self._safe(module, 3)
        nonce = self._safe(self._h(role_id, 10), 10)
        return f"{company}:{system}:{module_code}:{maturity}:{subtype}:{suffix}:{nonce}"

    @measure_performance()
    def assign(
        self,
        tree_view: List[Dict[str, Any]],
        role_module_map: Dict[str, str],
        composite_roles: List[Dict[str, Any]] | None = None,
        business_roles: List[Dict[str, Any]] | None = None,
        cfg: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = cfg or {}
        naming_cfg = cfg.get("nomenclature", {})
        registry: List[Dict[str, Any]] = []
        aliases: Dict[str, str] = {}
        reverse_aliases: Dict[str, str] = {}

        def register(old_id: str, new_id: str, role_kind: str, module: str) -> None:
            if not str(old_id).strip() or not str(new_id).strip():
                return
            aliases[old_id] = new_id
            reverse_aliases[new_id] = old_id
            registry.append(
                {
                    "old_id": old_id,
                    "new_id": new_id,
                    "role_kind": role_kind,
                    "module": str(module).upper(),
                    "export_scope": "sap_authorization",
                }
            )

        for master in tree_view:
            master_id = str(master.get("role_id", ""))
            module = str(role_module_map.get(master_id, "OT"))
            register(master_id, self._simple_name(master_id, module, "master", naming_cfg), "master", module)
            stack = list(master.get("derivatives", []) or [])
            while stack:
                node = stack.pop()
                role_id = str(node.get("role_id", ""))
                register(role_id, self._simple_name(role_id, module, "derived", naming_cfg), "derived", module)
                stack.extend(node.get("derivatives", []) or [])

        for item in composite_roles or []:
            composite_id = str(item.get("composite_role_id", ""))
            module = str(item.get("module", "OTHER")).upper()
            register(composite_id, self._composite_name(composite_id, naming_cfg), "composite", module)

        for item in business_roles or []:
            business_role_id = str(item.get("business_role_id", ""))
            modules = sorted({str(master).split(":")[2] if ":" in str(master) else "OTHER" for master in item.get("dominant_masters", [])})
            module = modules[0] if len(modules) == 1 else "MIXED"
            register(business_role_id, self._business_role_name(business_role_id, naming_cfg), "business_role", module)

        return {
            "aliases": aliases,
            "reverse_aliases": reverse_aliases,
            "registry": registry,
            "patterns": {
                "simple_derived": "AAA:XXXX:MM:M/V:S/D:SBB:NNZZZZZZZZ",
                "composite": "CP:AAA:XXXX:NNZZZZZZZZZZ",
                "business_role": "PT:AAA:XXXX:NNZZZZZZZZZZ",
            },
        }
