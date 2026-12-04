from __future__ import annotations

import numpy as np


def build_markov_support(
    tx_ids: np.ndarray,
    case_offsets: np.ndarray,
    n_tcodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    transition_matrix = np.zeros((int(n_tcodes), int(n_tcodes)), dtype=np.int32)
    support_vector = np.zeros((int(n_tcodes),), dtype=np.int32)
    last_seen = np.full((int(n_tcodes),), -1, dtype=np.int32)

    for case_idx in range(max(0, int(len(case_offsets)) - 1)):
        start = int(case_offsets[case_idx])
        end = int(case_offsets[case_idx + 1])
        if end <= start:
            continue
        if end - start >= 2:
            for pos in range(start, end - 1):
                current_tx = int(tx_ids[pos])
                next_tx = int(tx_ids[pos + 1])
                transition_matrix[current_tx, next_tx] += 1
        for pos in range(start, end):
            tx_id = int(tx_ids[pos])
            if last_seen[tx_id] != case_idx:
                last_seen[tx_id] = case_idx
                support_vector[tx_id] += 1

    return transition_matrix, support_vector
