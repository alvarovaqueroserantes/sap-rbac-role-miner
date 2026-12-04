from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import networkx as nx
except Exception:  # pragma: no cover
    nx = None

try:
    from community import community_louvain
except Exception:  # pragma: no cover
    community_louvain = None

try:  # pragma: no cover
    import tensorly as tl
    from tensorly.decomposition import parafac
except Exception:  # pragma: no cover
    tl = None
    parafac = None

from utils.performance import measure_performance


logger = logging.getLogger(__name__)


def _mine_fca_for_partition(
    partition_tx: Dict[str, Set[str]],
    min_support: float,
    min_transactions_per_role: int,
) -> List[Set[str]]:
    if not partition_tx:
        return []
    num_users = len(partition_tx)
    min_count = max(1, int(num_users * min_support))
    base_profiles = {frozenset(txs) for txs in partition_tx.values() if len(txs) >= min_transactions_per_role}
    all_closed = set(base_profiles)
    frontier = set(base_profiles)

    while frontier:
        next_frontier = set()
        for s1 in frontier:
            for s2 in all_closed:
                inter = s1.intersection(s2)
                if len(inter) >= min_transactions_per_role and inter not in all_closed:
                    next_frontier.add(inter)
        all_closed.update(next_frontier)
        frontier = next_frontier

    candidates: List[Set[str]] = []
    tx_sets = [frozenset(v) for v in partition_tx.values()]
    for concept in all_closed:
        count = sum(1 for s in tx_sets if concept.issubset(s))
        if count >= min_count:
            candidates.append(set(concept))
    return candidates


class TransactionMiner:
    """
    V3.0 - Louvain + FCA paralelo por comunidad.
    """

    def __init__(self, min_support: float = 0.05, min_transactions_per_role: int = 2, seed: int = 42):
        self.min_support = float(min_support)
        self.min_transactions_per_role = int(min_transactions_per_role)
        self.seed = int(seed)

    @staticmethod
    def _read_csv_auto(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        separators = [",", ";", "\t", "|"]
        encodings = ["utf-8-sig", "utf-8", "latin1"]
        best = pd.DataFrame()
        for enc in encodings:
            for sep in separators:
                try:
                    df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
                except Exception:
                    continue
                if len(df.columns) > len(best.columns):
                    best = df
                if len(df.columns) > 4:
                    return df
        return best

    @staticmethod
    def _reverse_module_overrides(overrides: Dict[str, Sequence[str]]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for module, txs in (overrides or {}).items():
            m = str(module).strip().upper()
            for tx in txs or []:
                t = str(tx).strip().upper()
                if t:
                    out[t] = m
        return out

    @staticmethod
    def _infer_from_prefix(tcode: str, prefix_map: Dict[str, Sequence[str]]) -> str | None:
        tx = str(tcode).strip().upper()
        for module, prefixes in (prefix_map or {}).items():
            m = str(module).strip().upper()
            for pref in prefixes or []:
                p = str(pref).strip().upper()
                if not p:
                    continue
                if tx.startswith(p):
                    return m
        return None

    @staticmethod
    def _infer_from_tadir(tcode: str, tadir_map: Dict[str, Dict[str, str]], modules: Sequence[str]) -> str | None:
        meta = tadir_map.get(str(tcode).strip().upper(), {})
        if not meta:
            return None
        devclass = str(meta.get("DEVCLASS", "")).upper()
        component = str(meta.get("COMPONENT", "")).upper()
        haystack = f"{devclass}::{component}"
        for m in modules:
            if m and m in haystack:
                return m
        return None

    def build_tcode_module_map(
        self,
        tcodes: Sequence[str],
        cfg: Dict[str, Any],
        data_dir: str,
        valid_tcodes: Sequence[str] | None = None,
        tcode_alias_map: Dict[str, str] | None = None,
    ) -> Dict[str, str]:
        rules = cfg.get("rules", {})
        default_module = str(rules.get("default_module", "OTHER")).upper()
        prefix_map = {str(k).upper(): list(v) for k, v in rules.get("module_prefix_map", {}).items()}
        override_map = self._reverse_module_overrides(rules.get("module_overrides", {}))
        modules = sorted(prefix_map.keys())

        tadir_map: Dict[str, Dict[str, str]] = {}
        path_tadir = Path(data_dir) / "TADIR-TRAN.csv"
        df_tadir = self._read_csv_auto(path_tadir)
        if not df_tadir.empty:
            cols = {str(c).strip().upper(): c for c in df_tadir.columns}
            obj_col = cols.get("OBJ_NAME")
            dev_col = cols.get("DEVCLASS")
            cmp_col = cols.get("COMPONENT")
            if obj_col:
                for row in df_tadir.itertuples(index=False):
                    tx = str(getattr(row, obj_col)).strip().upper()
                    if not tx:
                        continue
                    tadir_map[tx] = {
                        "DEVCLASS": str(getattr(row, dev_col)).strip() if dev_col else "",
                        "COMPONENT": str(getattr(row, cmp_col)).strip() if cmp_col else "",
                    }

        out: Dict[str, str] = {}
        allowed_tcodes = {str(tx).strip().upper() for tx in (valid_tcodes or []) if str(tx).strip()}
        alias_map = {str(k).upper(): str(v).upper() for k, v in (tcode_alias_map or {}).items()}
        for tx in sorted({str(x).strip().upper() for x in tcodes if str(x).strip()}):
            if allowed_tcodes and tx not in allowed_tcodes:
                continue
            tx = alias_map.get(tx, tx)
            if tx in override_map:
                out[tx] = override_map[tx]
                continue
            module = self._infer_from_tadir(tx, tadir_map, modules)
            if module:
                out[tx] = module
                continue
            module = self._infer_from_prefix(tx, prefix_map)
            out[tx] = module or default_module
        return out

    @staticmethod
    def _candidate_modules(candidate: Set[str], tcode_module_map: Dict[str, str]) -> Set[str]:
        mods = {str(tcode_module_map.get(tx, "OTHER")).upper() for tx in candidate if tx}
        return {m for m in mods if m}

    @staticmethod
    def _org_signature(user: str, empirical_org_data: Dict[str, Dict[str, List[str]]], ordered_fields: Sequence[str]) -> str:
        field_parts: List[str] = []
        user_map = empirical_org_data.get(str(user), {}) if isinstance(empirical_org_data, dict) else {}
        for field in ordered_fields:
            vals = [str(v).strip() for v in user_map.get(str(field).upper(), []) if str(v).strip()]
            field_parts.append(f"{str(field).upper()}={vals[0] if vals else '$TBD_ORG_DATA$'}")
        return "|".join(field_parts) if field_parts else "ORG=$TBD_ORG_DATA$"

    def _build_bigclam_memberships(self, m_tx: Dict[str, Set[str]], k: int, iterations: int = 60) -> Dict[str, List[float]]:
        users = sorted(m_tx.keys())
        if not users:
            return {}
        k = max(2, min(int(k), max(2, len(users))))
        adjacency = np.zeros((len(users), len(users)), dtype=np.float32)
        for i, user_i in enumerate(users):
            tx_i = m_tx[user_i]
            for j in range(i + 1, len(users)):
                tx_j = m_tx[users[j]]
                inter = len(tx_i.intersection(tx_j))
                union = len(tx_i.union(tx_j))
                weight = float(inter) / float(max(1, union))
                adjacency[i, j] = weight
                adjacency[j, i] = weight
        rng = np.random.default_rng(self.seed)
        memberships = rng.random((len(users), k), dtype=np.float32) + 0.1
        for _ in range(max(10, int(iterations))):
            reconstruction = memberships @ memberships.T
            numerator = adjacency @ memberships
            denominator = np.maximum(reconstruction @ memberships, 1e-6)
            memberships *= numerator / denominator
            memberships = np.clip(memberships, 1e-6, None)
        memberships /= np.maximum(memberships.sum(axis=1, keepdims=True), 1e-6)
        return {
            user: [round(float(value), 6) for value in memberships[idx].tolist()]
            for idx, user in enumerate(users)
        }

    def _build_tensor_payload(
        self,
        m_tx: Dict[str, Set[str]],
        empirical_org_data: Dict[str, Dict[str, List[str]]],
        ordered_fields: Sequence[str],
        rank: int,
    ) -> Dict[str, Any]:
        users = sorted(m_tx.keys())
        txs = sorted({tx for values in m_tx.values() for tx in values})
        org_signatures = sorted({self._org_signature(user, empirical_org_data, ordered_fields) for user in users}) or ["ORG=$TBD_ORG_DATA$"]
        if not users or not txs:
            return {
                "users": users,
                "txs": txs,
                "org_signatures": org_signatures,
                "user_factors": [],
                "tx_factors": [],
                "org_factors": [],
            }
        u_idx = {user: idx for idx, user in enumerate(users)}
        t_idx = {tx: idx for idx, tx in enumerate(txs)}
        o_idx = {signature: idx for idx, signature in enumerate(org_signatures)}
        tensor = np.zeros((len(users), len(txs), len(org_signatures)), dtype=np.float32)
        for user, user_txs in m_tx.items():
            sig = self._org_signature(user, empirical_org_data, ordered_fields)
            for tx in user_txs:
                tensor[u_idx[user], t_idx[tx], o_idx[sig]] = 1.0

        effective_rank = max(1, min(int(rank), min(tensor.shape)))
        if parafac is not None and tl is not None:
            weights, factors = parafac(tl.tensor(tensor), rank=effective_rank, init="svd", random_state=self.seed)
            user_factors = factors[0] * weights
            tx_factors = factors[1]
            org_factors = factors[2]
        else:
            unfolded = tensor.reshape(len(users), len(txs) * len(org_signatures))
            u, s, vh = np.linalg.svd(unfolded, full_matrices=False)
            effective_rank = min(effective_rank, len(s))
            user_factors = u[:, :effective_rank] * s[:effective_rank]
            tx_unfold = tensor.transpose(1, 0, 2).reshape(len(txs), len(users) * len(org_signatures))
            tu, ts, _ = np.linalg.svd(tx_unfold, full_matrices=False)
            org_unfold = tensor.transpose(2, 0, 1).reshape(len(org_signatures), len(users) * len(txs))
            ou, os, _ = np.linalg.svd(org_unfold, full_matrices=False)
            tx_factors = tu[:, :effective_rank] * ts[:effective_rank]
            org_factors = ou[:, :effective_rank] * os[:effective_rank]
        return {
            "users": users,
            "txs": txs,
            "org_signatures": org_signatures,
            "user_factors": np.asarray(user_factors, dtype=np.float32).round(6).tolist(),
            "tx_factors": np.asarray(tx_factors, dtype=np.float32).round(6).tolist(),
            "org_factors": np.asarray(org_factors, dtype=np.float32).round(6).tolist(),
        }

    def _build_user_graph(self, m_tx: Dict[str, Set[str]]):
        if nx is None:
            return None
        users = sorted(m_tx.keys())
        g = nx.Graph()
        g.add_nodes_from(users)
        for i in range(len(users)):
            ui = users[i]
            s1 = m_tx[ui]
            if not s1:
                continue
            for j in range(i + 1, len(users)):
                uj = users[j]
                s2 = m_tx[uj]
                if not s2:
                    continue
                inter = len(s1.intersection(s2))
                if inter == 0:
                    continue
                union = len(s1.union(s2))
                w = float(inter) / float(max(1, union))
                if w > 0:
                    g.add_edge(ui, uj, weight=w)
        return g

    def _detect_communities(self, m_tx: Dict[str, Set[str]]) -> Dict[str, int]:
        users = sorted(m_tx.keys())
        if not users:
            return {}
        g = self._build_user_graph(m_tx)
        if g is None or g.number_of_edges() == 0:
            return {u: idx for idx, u in enumerate(users)}
        if community_louvain is not None:
            part = community_louvain.best_partition(g, weight="weight", random_state=self.seed)
            return {str(k): int(v) for k, v in part.items()}
        communities = list(nx.algorithms.community.greedy_modularity_communities(g, weight="weight"))
        out: Dict[str, int] = {}
        for idx, group in enumerate(communities):
            for user in group:
                out[str(user)] = idx
        for user in users:
            out.setdefault(user, len(out))
        return out

    @measure_performance()
    def _mine_candidates_legacy(
        self,
        m_tx: Dict[str, Set[str]],
        community_labels: Dict[str, int] | None = None,
        semantic_components: Sequence[Sequence[str]] | None = None,
        tcode_module_map: Dict[str, str] | None = None,
        enforce_atomic_modules: bool = True,
        n_jobs: int = 1,
    ) -> Tuple[List[Set[str]], Dict[str, Any]]:
        logger.info("[F2] Minería híbrida Louvain + FCA...")
        if not m_tx:
            return [], {"community_labels": {}, "n_communities": 0}

        labels = community_labels or self._detect_communities(m_tx)
        buckets: Dict[int, Dict[str, Set[str]]] = defaultdict(dict)
        for user, txs in m_tx.items():
            buckets[int(labels.get(user, -1))][user] = txs

        partitions = [(pid, ptx) for pid, ptx in sorted(buckets.items(), key=lambda x: x[0])]
        mined: List[Set[str]] = []
        if n_jobs and n_jobs > 1 and len(partitions) > 1:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                futs = [
                    ex.submit(
                        _mine_fca_for_partition,
                        ptx,
                        self.min_support,
                        self.min_transactions_per_role,
                    )
                    for _, ptx in partitions
                ]
                for fut in tqdm(futs, desc="FCA comunidades", unit="partición"):
                    mined.extend(fut.result())
        else:
            for _, ptx in tqdm(partitions, desc="FCA comunidades", unit="partición"):
                mined.extend(_mine_fca_for_partition(ptx, self.min_support, self.min_transactions_per_role))

        module_map = tcode_module_map or {}

        if semantic_components:
            for comp in semantic_components:
                comp_set = {str(t).strip().upper() for t in comp if str(t).strip()}
                if len(comp_set) >= self.min_transactions_per_role:
                    if enforce_atomic_modules and module_map:
                        grouped: Dict[str, Set[str]] = defaultdict(set)
                        for tx in comp_set:
                            grouped[str(module_map.get(tx, "OTHER")).upper()].add(tx)
                        for gset in grouped.values():
                            if len(gset) >= self.min_transactions_per_role:
                                mined.append(gset)
                    else:
                        mined.append(comp_set)

        dedup: Dict[Tuple[str, ...], Set[str]] = {}
        candidate_modules: Dict[Tuple[str, ...], str] = {}
        for cand in mined:
            c = {str(x).strip().upper() for x in cand if str(x).strip()}
            if len(c) < self.min_transactions_per_role:
                continue
            if enforce_atomic_modules and module_map:
                mods = self._candidate_modules(c, module_map)
                if len(mods) > 1:
                    continue
                candidate_modules[tuple(sorted(c))] = next(iter(mods), "OTHER")
            else:
                mods = self._candidate_modules(c, module_map) if module_map else {"OTHER"}
                candidate_modules[tuple(sorted(c))] = next(iter(mods), "OTHER")
            dedup[tuple(sorted(c))] = c
        candidates = list(dedup.values())
        candidates.sort(key=lambda s: (len(s), sorted(s)), reverse=True)
        logger.info("[F2] Candidatos válidos=%d comunidades=%d", len(candidates), len(partitions))
        return candidates, {
            "community_labels": labels,
            "n_communities": len(partitions),
            "candidate_modules": {"|".join(k): v for k, v in candidate_modules.items()},
        }

    @measure_performance()
    def mine_candidates(
        self,
        m_tx: Dict[str, Set[str]],
        empirical_org_data: Dict[str, Dict[str, List[str]]],
        workflow_atoms: Sequence[Dict[str, Any]] | None = None,
        tcode_module_map: Dict[str, str] | None = None,
        cfg: Dict[str, Any] | None = None,
    ) -> Tuple[List[Set[str]], Dict[str, Any]]:
        cfg = cfg or {}
        runtime_cfg = cfg.get("runtime", {})
        thresholds = runtime_cfg.get("thresholds", {})
        rules = cfg.get("rules", {})
        ordered_fields = [str(x).upper() for x in rules.get("org_level_order", ["BUKRS", "WERKS", "EKORG"])]
        module_map = tcode_module_map or {}
        communities = self._build_bigclam_memberships(
            m_tx=m_tx,
            k=int(thresholds.get("bigclam_communities", 6)),
        )
        tensor_payload = self._build_tensor_payload(
            m_tx=m_tx,
            empirical_org_data=empirical_org_data,
            ordered_fields=ordered_fields,
            rank=int(thresholds.get("cp_rank", 32)),
        )
        txs = tensor_payload.get("txs", [])
        org_signatures = tensor_payload.get("org_signatures", [])
        tx_factors = np.asarray(tensor_payload.get("tx_factors", []), dtype=np.float32)
        org_factors = np.asarray(tensor_payload.get("org_factors", []), dtype=np.float32)

        candidates: List[Set[str]] = []
        candidate_blueprints: List[Dict[str, Any]] = []
        if tx_factors.size > 0:
            factor_count = tx_factors.shape[1]
            for factor_idx in range(factor_count):
                tx_scores = tx_factors[:, factor_idx]
                top_tx_idx = np.argsort(tx_scores)[::-1][: max(self.min_transactions_per_role, 6)]
                candidate = {str(txs[idx]).upper() for idx in top_tx_idx if float(tx_scores[idx]) > 0}
                if len(candidate) < self.min_transactions_per_role:
                    continue
                if module_map:
                    grouped: Dict[str, Set[str]] = defaultdict(set)
                    for tx in candidate:
                        grouped[str(module_map.get(tx, "OTHER")).upper()].add(tx)
                    candidate = max(grouped.values(), key=len)
                dominant_org = ""
                if org_factors.size > 0 and factor_idx < org_factors.shape[1]:
                    dominant_org = str(org_signatures[int(np.argmax(org_factors[:, factor_idx]))])
                related_workflows = []
                for atom in workflow_atoms or []:
                    atom_txs = {str(tx).upper() for tx in atom.get("transactions", [])}
                    if len(atom_txs.intersection(candidate)) >= max(1, len(candidate) // 2):
                        candidate.update(atom_txs)
                        related_workflows.append(str(atom.get("atom_id")))
                candidate = {tx for tx in candidate if tx}
                if len(candidate) < self.min_transactions_per_role:
                    continue
                candidates.append(set(sorted(candidate)))
                candidate_blueprints.append(
                    {
                        "candidate_id": f"SEED_{len(candidate_blueprints)+1:04d}",
                        "factor_index": int(factor_idx),
                        "transactions": sorted(candidate),
                        "dominant_org_signature": dominant_org,
                        "module": str(next(iter(self._candidate_modules(candidate, module_map)), "OTHER")).upper() if module_map else "OTHER",
                        "related_workflows": related_workflows,
                    }
                )

        if workflow_atoms:
            for atom in workflow_atoms:
                atom_txs = {str(tx).upper() for tx in atom.get("transactions", []) if str(tx).strip()}
                if len(atom_txs) < self.min_transactions_per_role:
                    continue
                if module_map and len(self._candidate_modules(atom_txs, module_map)) > 1:
                    grouped: Dict[str, Set[str]] = defaultdict(set)
                    for tx in atom_txs:
                        grouped[str(module_map.get(tx, "OTHER")).upper()].add(tx)
                    atom_txs = max(grouped.values(), key=len)
                candidates.append(set(sorted(atom_txs)))
                candidate_blueprints.append(
                    {
                        "candidate_id": f"SEED_{len(candidate_blueprints)+1:04d}",
                        "factor_index": -1,
                        "transactions": sorted(atom_txs),
                        "dominant_org_signature": "",
                        "module": str(next(iter(self._candidate_modules(atom_txs, module_map)), "OTHER")).upper() if module_map else "OTHER",
                        "related_workflows": [str(atom.get("atom_id"))],
                    }
                )

        dedup: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        for blueprint in candidate_blueprints:
            key = tuple(sorted(blueprint["transactions"]))
            if len(key) < self.min_transactions_per_role:
                continue
            dedup.setdefault(key, blueprint)
        candidates = [set(key) for key in dedup.keys()]
        candidate_blueprints = [dedup[key] for key in sorted(dedup.keys(), key=lambda item: (-len(item), item))]
        candidates.sort(key=lambda item: (len(item), sorted(item)), reverse=True)
        community_labels = {
            user: int(np.argmax(weights)) if weights else 0
            for user, weights in communities.items()
        }
        return candidates, {
            "community_labels": community_labels,
            "community_memberships": {
                "users": communities,
                "n_communities": max(0, max(community_labels.values(), default=-1) + 1),
            },
            "tensor_factors": tensor_payload,
            "candidate_blueprints": candidate_blueprints,
        }
