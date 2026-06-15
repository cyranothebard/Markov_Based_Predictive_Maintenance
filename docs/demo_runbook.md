# Demo Runbook

## Objective

Demonstrate that predictive signals are translated into explainable maintenance decisions.

## Preflight

- `pip install -r requirements.txt`
- `python scripts/generate_demo_data.py`
- `python -m pytest tests/ -v`
- `streamlit run app/streamlit_app.py`

## Storyline

1. Show health-state classification per asset.
2. Show failure probability and RUL context.
3. Show recommendation with rationale.
4. Show economic impact and prioritization.
5. Show automation preview trigger path.

## Key Demo Message

This is not just failure prediction. It is decision support with explainability and business impact.

## Automation Preview Scope

Risk threshold exceeded
-> Recommendation generated
-> Maintenance review task triggered

(Preview only, not full orchestration.)
