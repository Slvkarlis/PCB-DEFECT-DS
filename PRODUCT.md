# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + Vite (user's choice, 2026-12-03), built to static files served by the existing FastAPI app (`app/server.py`) on CPU. The Python API is unchanged.

## Users

Primary: a jury or audience watching a demonstration of the project (end-of-studies project defence, demo). The presenter drives the app live and needs each result to be immediately readable and explainable. The tool must also look credible as a real inspection-station tool.

## Product Purpose

PCB Intelligence inspects photos of printed circuit boards on CPU: it detects defects on bare boards, counts components on assembled boards, checks a BOM, identifies a known board, and (when models are installed) flags anomalies on assembled boards, compares to a Gerber design and reads IC markings. Success: a photo goes in, and within seconds the audience understands the verdict, where the problems are, and how much to trust them.

## Positioning

An end-to-end, honest inspection platform built on the project's own measured models: every result carries its measured reliability and its limits (recall, false alarms, experimental flags) instead of overstated claims.

## Operating Context

- Flow: drop a photo, choose board type / scale / sensitivity, optionally add a BOM CSV or Gerber file, analyse, read the verdict and annotated image, ask the rule-based assistant, export PDF/CSV.
- Screens: Inspection, History, Dashboard, Board library, Modules.
- Test files: `samples/` and `samples/jamais_vues/` (unseen images per module).
- Analysis takes ~1–10 s on CPU (component model ~6.7 s).

## Capabilities and Constraints

- All existing functions must be kept (user, 2026-12-03): inspection, history, dashboard, boards library, modules, assistant, BOM, Gerber, PDF/CSV export.
- API: see docstring of `app/server.py` (`/api/info`, `/api/analyze`, `/api/inspections…`, `/api/stats`, `/api/boards…`).
- Some modules may be unavailable (PCBA anomalies, OCR) — the UI must show this honestly.
- Interface language: French.

## Brand Commitments

Name: "PCB Intelligence". No logo or other brand asset exists.

## Evidence on Hand

Measured results in `reports/`, `docs/PLATEFORME.md`, `samples/jamais_vues/LISEZMOI.md`. No customers, testimonials or deployments exist: none may be invented.

## Product Principles

1. The verdict first, then the evidence: what is wrong, where, how sure.
2. Honesty over impression: show measured limits and experimental status next to results.
3. Every result is explainable live by a presenter in one sentence.
4. Nothing hidden that a user needs: unavailable modules say why.
