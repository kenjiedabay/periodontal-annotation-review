# Project scripts

Executable research utilities are grouped by the dataset or scope they operate on:

- `denpar/`: DenPAR exploratory analysis, pseudo-label preparation, and audits.
- `gingivitis/`: gingivitis cleaning, split freezing, and ordinal-label audits.
- `perio_kpt/`: Perio-KPT exploratory analysis.
- `project/`: repository-wide research-readiness checks.

Reusable application and model code remains under `backend/app/`. Source datasets
remain read-only under `datasets/sources/`; generated outputs belong under
`datasets/prepared/`, `artifacts/`, or `models/`.
