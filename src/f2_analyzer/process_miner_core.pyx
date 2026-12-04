# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True

from __future__ import annotations

import numpy as np
cimport numpy as cnp


def build_markov_support(
    cnp.int32_t[:] tx_ids,
    cnp.int32_t[:] case_offsets,
    int n_tcodes,
):
    cdef cnp.ndarray[cnp.int32_t, ndim=2] transition_matrix = np.zeros((n_tcodes, n_tcodes), dtype=np.int32)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] support_vector = np.zeros((n_tcodes,), dtype=np.int32)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] last_seen = np.full((n_tcodes,), -1, dtype=np.int32)

    cdef cnp.int32_t[:, :] transitions_view = transition_matrix
    cdef cnp.int32_t[:] support_view = support_vector
    cdef cnp.int32_t[:] seen_view = last_seen

    cdef Py_ssize_t case_idx
    cdef Py_ssize_t pos
    cdef int start
    cdef int end
    cdef int current_tx
    cdef int next_tx
    cdef int tx_id

    for case_idx in range(case_offsets.shape[0] - 1):
        start = case_offsets[case_idx]
        end = case_offsets[case_idx + 1]
        if end <= start:
            continue
        if end - start >= 2:
            for pos in range(start, end - 1):
                current_tx = tx_ids[pos]
                next_tx = tx_ids[pos + 1]
                transitions_view[current_tx, next_tx] += 1
        for pos in range(start, end):
            tx_id = tx_ids[pos]
            if seen_view[tx_id] != case_idx:
                seen_view[tx_id] = case_idx
                support_view[tx_id] += 1

    return transition_matrix, support_vector
