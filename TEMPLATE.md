# DataPilot AI — Architecture & Developer Reference

## Stack Overview
- **Frontend**: React 19, Vite, TypeScript, Tailwind CSS v4, TanStack React Query, Recharts, Lucide Icons, Sonner toasts (`http://localhost:3000`).
- **Backend**: FastAPI + Pydantic v2 + Uvicorn (`http://localhost:8000`), backed by MongoDB (`MONGO_URL` / `DB_NAME`) with an automatic in-memory fallback store when MongoDB is not running locally.
- **ML & Analytics Libraries**: pandas, numpy, scipy, scikit-learn, xgboost, lightgbm, optuna, reportlab, pillow, pyarrow.

## Local Routing & Environment
- Vite proxies all `/api/*` requests to `http://localhost:8000`.
- Backend reads `backend/.env` configuration (`MONGO_URL`, `DB_NAME`, `CORS_ORIGINS`, plus optional `GEMINI_API_KEY` / `APIFY_API_KEY`). Keys pasted and verified/saved in the Copilot API Key bar are automatically persisted to `backend/.env` and loaded into `os.environ` immediately. See `.env.example` for template variables.
- Startup seeds the default `preview-healthcare-cohort` dataset in memory so dashboard sections (Full Raw Data Preview, Statistics, Visualizations, AutoML & Adjustable Prediction Output Explorer, Explainability, Copilot, MLOps drift, PDF/JSON Export) work immediately on initial load.

## Theme Architecture
- `frontend/src/lib/theme.tsx` manages `"light" | "dark" | "system"` mode (`"system"` default), listens to `prefers-color-scheme: dark`, persists selection in `localStorage` (`datapilot-theme`), and toggles `.dark` / `.light` on `<html>`.
- `frontend/index.html` applies the saved/system theme class before first paint to avoid theme flicker.

## Verification Commands
- Backend tests: `cd backend && python -m pytest tests/test_platform.py -v`
- Frontend typecheck: `cd frontend && node node_modules/typescript/bin/tsc -b --noEmit`
- Frontend lint: `cd frontend && node node_modules/oxlint/bin/oxlint`
- Frontend build: `cd frontend && node node_modules/vite/bin/vite.js build`
