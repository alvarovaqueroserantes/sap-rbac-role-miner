# SAP RBAC Role Miner

> Mines role-based access control (RBAC) designs for SAP from usage logs, with multi-objective optimisation and segregation-of-duties validation.

![domain](https://img.shields.io/badge/domain-Enterprise%20AI-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-MIT-blue)

**Domain:** Enterprise AI · Optimisation  ·  **Topics:** `sap` `rbac` `multi-objective-optimization` `process-mining` `enterprise-ai`

---

## 1. Problem

SAP role catalogues grow into thousands of overlapping roles; redesigning them by hand is slow and risks segregation-of-duties (SoD) conflicts.

## 2. Approach

A phased pipeline: filter valid transactions (TADIR), learn usage patterns with process mining and lightweight embeddings, infer organisational structure, then search role designs with MOEA/D multi-objective optimisation into a two-level hierarchy validated against GRC/SoD rules.

## 3. Architecture

```mermaid
flowchart LR
  L[User / role / tcode logs] --> F[TADIR transaction filter]
  F --> PM[Process mining + embeddings]
  PM --> O[Organisational inference]
  O --> M[MOEA/D multi-objective search]
  M --> H[Two-level role hierarchy]
  H --> V[GRC / SoD validation]
```

## 4. Key capabilities

- Transaction filtering and usage profiling
- Multi-objective role optimisation (MOEA/D)
- Two-level SAP role hierarchy and composite roles
- SoD conflict validation
- Phase-by-phase runnable pipeline

## 5. Tech stack

Python · NumPy · pandas · pymoo-style evolutionary optimisation

## 6. Quickstart

```bash
pip install -r requirements.txt
# place SAP authorization exports (AGR_* tables) in data/; schemas are in data_contracts/
python main.py
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `src/` | Pipeline modules |
| `main_phase*.py` | Phase entry points |
| `configs/` | Run configurations |
| `data_contracts/` | Expected input schemas |
| `tests/` | Tests |

## 8. Design decisions

- Explicit data contracts so the miner runs on any SAP export.
- SoD validation as a hard constraint, not a score.

## 9. Status & data policy

Working backend. No real user or role data included; bring exports that match `data_contracts/`.

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime and are never committed.

## 10. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: MIT. See [LICENSE](LICENSE).
