from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import networkx as nx
except Exception:  # pragma: no cover
    nx = None

from utils.performance import measure_performance, set_runtime_context

from .process_miner_core_fallback import build_markov_support as _build_markov_support_fallback


def _truthy_env(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_process_miner_backend(runtime_cfg: Dict[str, Any] | None = None) -> tuple[str, Any]:
    runtime_cfg = runtime_cfg or {}
    native_cfg = runtime_cfg.get("native_extensions", {}) if isinstance(runtime_cfg, dict) else {}
    required = _truthy_env(os.getenv("SAP_NATIVE_REQUIRED")) or str(native_cfg.get("mode", "preferred")).strip().lower() == "required"
    try:
        from .process_miner_core import build_markov_support as build_markov_support_native

        return "cython", build_markov_support_native
    except Exception as exc:  # pragma: no cover
        if required:
            raise RuntimeError(
                "Native process miner extension is required. Build the project with 'python3 -m pip install -e .' "
                "or unset SAP_NATIVE_REQUIRED for local fallback mode."
            ) from exc
        return "python", _build_markov_support_fallback


class ProcessMiner:
    """
    Fase 1 - process mining Markoviano del runtime activo.
    """

    def __init__(self, prob_threshold: float = 0.95, min_support: int = 20):
        self.prob_threshold = float(prob_threshold)
        self.min_support = int(min_support)
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _union_find_components(edges: Sequence[Tuple[str, str]]) -> List[List[str]]:
        parent: Dict[str, str] = {}

        def find(node: str) -> str:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(left: str, right: str) -> None:
            parent_left = find(left)
            parent_right = find(right)
            if parent_left != parent_right:
                parent[parent_right] = parent_left

        for left, right in edges:
            union(left, right)

        groups: Dict[str, List[str]] = defaultdict(list)
        for node in parent:
            groups[find(node)].append(node)
        return [sorted(set(values)) for values in groups.values() if values]

    @staticmethod
    def _ordered_sequences(df_trt: pd.DataFrame) -> List[List[str]]:
        if df_trt.empty:
            return []
        ordered = df_trt.sort_values(["User", "Periodo", "_row_idx"], kind="mergesort")
        sequences: List[List[str]] = []
        for _, group in ordered.groupby("User", sort=False):
            txs = [str(tx).upper() for tx in group["TCODE"].astype(str).tolist() if str(tx).strip()]
            if txs:
                sequences.append(txs)
        return sequences

    @staticmethod
    def _encode_sequences(sequences: Sequence[Sequence[str]]) -> tuple[List[str], np.ndarray, np.ndarray]:
        tx_codes = sorted({str(tx).upper() for seq in sequences for tx in seq if str(tx).strip()})
        if not tx_codes:
            return [], np.zeros((0,), dtype=np.int32), np.zeros((1,), dtype=np.int32)
        tx_index = {tx: idx for idx, tx in enumerate(tx_codes)}
        encoded: List[int] = []
        offsets: List[int] = [0]
        for seq in sequences:
            for tx in seq:
                normalized = str(tx).strip().upper()
                if normalized in tx_index:
                    encoded.append(tx_index[normalized])
            offsets.append(len(encoded))
        return tx_codes, np.asarray(encoded, dtype=np.int32), np.asarray(offsets, dtype=np.int32)

    @staticmethod
    def _transition_payload_from_matrix(
        tx_codes: Sequence[str],
        transition_matrix: np.ndarray,
        prob_threshold: float,
        min_support: int,
    ) -> Dict[str, Any]:
        if transition_matrix.size == 0:
            return {"transition_stats": [], "strong_edges": [], "edge_counts": {}}
        out_counts = np.asarray(transition_matrix.sum(axis=1), dtype=np.int64).reshape(-1)
        transition_stats: List[Dict[str, Any]] = []
        strong_edges: List[Tuple[str, str]] = []
        edge_counts: Dict[Tuple[str, str], int] = {}
        rows, cols = np.nonzero(transition_matrix)
        for row, col in sorted(zip(rows.tolist(), cols.tolist()), key=lambda item: (tx_codes[item[0]], tx_codes[item[1]])):
            support = int(transition_matrix[row, col])
            src = str(tx_codes[row])
            dst = str(tx_codes[col])
            prob = float(support) / float(max(1, int(out_counts[row])))
            transition_stats.append(
                {
                    "from": src,
                    "to": dst,
                    "support": support,
                    "probability": round(prob, 6),
                }
            )
            edge_counts[(src, dst)] = support
            if support >= min_support and prob >= prob_threshold:
                strong_edges.append((src, dst))
        return {
            "transition_stats": transition_stats,
            "strong_edges": sorted(set(strong_edges)),
            "edge_counts": edge_counts,
        }

    @staticmethod
    def _gateways_from_edges(edges: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
        outgoing: Dict[str, set[str]] = defaultdict(set)
        incoming: Dict[str, set[str]] = defaultdict(set)
        for src, dst in edges:
            outgoing[str(src)].add(str(dst))
            incoming[str(dst)].add(str(src))
        gateways: List[Dict[str, Any]] = []
        for node, children in sorted(outgoing.items()):
            if len(children) > 1:
                gateways.append({"node": node, "gateway": "XOR", "branches": sorted(children)})
        for node, parents in sorted(incoming.items()):
            if len(parents) > 1:
                gateways.append({"node": node, "gateway": "AND", "branches": sorted(parents)})
        return gateways

    def _workflow_atoms_from_edges(
        self,
        strong_edges: Sequence[Tuple[str, str]],
        gateways: Sequence[Dict[str, Any]],
        tx_support_users: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        if not strong_edges:
            return []
        if nx is not None:
            graph = nx.Graph()
            graph.add_edges_from(strong_edges)
            components = [sorted(component) for component in nx.connected_components(graph)] if graph.number_of_nodes() else []
        else:
            components = self._union_find_components(strong_edges)

        gateway_map = defaultdict(list)
        for gateway in gateways:
            for branch in gateway.get("branches", []):
                gateway_map[str(branch)].append(gateway)
            gateway_map[str(gateway.get("node", ""))].append(gateway)

        atoms: List[Dict[str, Any]] = []
        for idx, component in enumerate(sorted(components, key=lambda values: (-len(values), values)), start=1):
            component_set = set(component)
            transitions = [
                {"from": src, "to": dst}
                for src, dst in strong_edges
                if src in component_set and dst in component_set
            ]
            atoms.append(
                {
                    "atom_id": f"WF_ATOM_{idx:04d}",
                    "transactions": sorted(component_set),
                    "transitions": transitions,
                    "gateways": sorted(
                        {f"{gate['gateway']}::{gate['node']}": gate for tx in component_set for gate in gateway_map.get(tx, [])}.values(),
                        key=lambda gate: (str(gate.get("gateway")), str(gate.get("node"))),
                    ),
                    "support_users": int(sum(tx_support_users.get(tx, 0) for tx in component_set)),
                    "support_transactions": int(len(component_set)),
                    "petri_subnet": {
                        "places": max(1, len(component_set) - 1),
                        "transitions": int(len(transitions)),
                    },
                }
            )
        return atoms

    @measure_performance()
    def build_workflow_atoms(self, df_trt: pd.DataFrame, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if df_trt.empty:
            return {
                "workflow_atoms": [],
                "semantic_links": [],
                "transition_stats": [],
                "locked_components": [],
                "process_model_summary": {
                    "algorithm": "heuristic_markov",
                    "backend": "python",
                    "places": 0,
                    "transitions": 0,
                    "gateways": 0,
                },
            }

        cfg = cfg or {}
        runtime_cfg = cfg.get("runtime", {})
        thresholds = {**cfg.get("thresholds", {}), **runtime_cfg.get("thresholds", {}), **cfg}
        prob_threshold = float(thresholds.get("markov_prob", self.prob_threshold))
        min_support = int(thresholds.get("markov_min_support", self.min_support))
        backend_name, build_markov_support = resolve_process_miner_backend(runtime_cfg)
        set_runtime_context(native_backend=backend_name)

        sequences = self._ordered_sequences(df_trt)
        tx_codes, tx_ids, case_offsets = self._encode_sequences(sequences)
        if not tx_codes:
            return {
                "workflow_atoms": [],
                "semantic_links": [],
                "transition_stats": [],
                "locked_components": [],
                "process_model_summary": {
                    "algorithm": "heuristic_markov",
                    "backend": backend_name,
                    "places": 0,
                    "transitions": 0,
                    "gateways": 0,
                },
            }

        transition_matrix, support_vector = build_markov_support(tx_ids, case_offsets, len(tx_codes))
        transition_payload = self._transition_payload_from_matrix(tx_codes, transition_matrix, prob_threshold, min_support)
        strong_edges = transition_payload["strong_edges"]
        gateways = self._gateways_from_edges(strong_edges)
        tx_support_users = {tx_codes[idx]: int(value) for idx, value in enumerate(np.asarray(support_vector).reshape(-1)) if int(value) > 0}
        workflow_atoms = self._workflow_atoms_from_edges(strong_edges, gateways, tx_support_users)
        locked_components = [sorted(atom["transactions"]) for atom in workflow_atoms]

        self.logger.info(
            "[F1][PROCESS-MINER] backend=%s sequences=%d tcodes=%d strong_edges=%d workflow_atoms=%d",
            backend_name,
            len(sequences),
            len(tx_codes),
            len(strong_edges),
            len(workflow_atoms),
        )
        return {
            "workflow_atoms": workflow_atoms,
            "semantic_links": [{"from": src, "to": dst} for src, dst in strong_edges],
            "transition_stats": transition_payload["transition_stats"],
            "locked_components": locked_components,
            "process_model_summary": {
                "algorithm": "heuristic_markov",
                "backend": backend_name,
                "workflow_atoms": len(workflow_atoms),
                "strong_edges": len(strong_edges),
                "gateways": len(gateways),
                "places": int(max(1, len(workflow_atoms))),
                "transitions": int(len(transition_payload["transition_stats"])),
                "petri_summary": {
                    "places": int(max(1, len(workflow_atoms))),
                    "transitions": int(len(transition_payload["transition_stats"])),
                    "invisible_transitions": 0,
                    "initial_marking": 1 if workflow_atoms else 0,
                    "final_marking": 1 if workflow_atoms else 0,
                },
            },
        }

    @measure_performance()
    def build_semantic_graph(self, df_trt: pd.DataFrame, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
        payload = self.build_workflow_atoms(df_trt, cfg)
        return {
            "semantic_links": payload.get("semantic_links", []),
            "transition_stats": payload.get("transition_stats", []),
            "locked_components": payload.get("locked_components", []),
            "workflow_atoms": payload.get("workflow_atoms", []),
            "process_model_summary": payload.get("process_model_summary", {}),
        }
