# Predictive Modeling of Localized Periodontal Disease

Research prototype for structural localization and expert-assisted periodontal research from anonymized dental images.

> Research use only. This project is not a medical device, does not provide a diagnosis, and does not replace review by a qualified dental professional.

## Structure

- `frontend/` React + TypeScript + Vite dashboard with Tailwind CSS.
- `backend/` FastAPI service with OpenCV-based image handling.
- `dataset/` staged data directories for raw, cleaned, processed, and JSON annotations.
- `models/` local model artifacts; no trained model is included in this prototype.
- `docs/` research notes and design documentation.

The existing `DenPAR Radiographs Dataset/` directory is kept as a local research reference. Do not publish patient-identifiable information or real radiographs to a public repository.

## Quick start

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

The API exposes `GET /health`; the frontend is available at the Vite URL shown in the terminal.

## Configuration

Copy `frontend/.env.example` to `frontend/.env` and `backend/.env.example` to `backend/.env` when local overrides are needed. No patient identifiers belong in environment files, JSON fixtures, logs, or filenames.

## Scope

This repository contains research training and inference experiments, plus an expert-review workflow. Their outputs remain structural or image-level research results; they are not clinically validated diagnosis, prognosis, treatment planning, or treatment recommendation.

## Model planning

Architecture recommendations grounded in the prepared dataset and annotation availability are documented in [docs/deep_learning_architecture_recommendation.md](docs/deep_learning_architecture_recommendation.md). Expert-validated clinical labels remain necessary before any claim about diagnosis, clinical-data fusion, or treatment planning.

The end-to-end environment, data, training, evaluation, and reproducibility workflow for the research-only ResNet-18 baseline is documented in [docs/experimental_model_setup.md](docs/experimental_model_setup.md).

## Research readiness audit

Run `python scripts/project/research_readiness_audit.py` to regenerate the evidence inventory in `artifacts/research-readiness-audit/`. The audit distinguishes held-out experiments and qualitative artifacts from blocked tasks. In particular, it keeps progression forecasting unavailable until a verified longitudinal pair manifest, prespecified target, and held-out evaluation are present.

## Experimental periodontal progression

The periapical report includes treated and untreated timeline illustrations and
separate hypothetical severity/regeneration demonstrations. Native disease,
severity and structural-analysis outputs remain unchanged. Install the source
and separate asset ZIP as described in [the integration guide](docs/periodontal_progression_install.txt).
