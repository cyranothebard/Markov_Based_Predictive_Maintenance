# Predictive Maintenance Decision Intelligence

Explainable maintenance decision support for industrial operations

## Quick Links

- [Architecture](docs/architecture.md)
- [BridgeOps Alignment](docs/bridgeops_alignment.md)
- [Demo Runbook](docs/demo-runbook.md)
- [Model Reference](docs/model_reference.md)
- [Screenshot Plan](docs/images/README.md)

## 1. Executive Summary

Predictive Maintenance Decision Intelligence upgrades predictive analytics into practical, explainable maintenance decision support.

The project combines health-state modeling, failure-risk estimation, recommendation logic, and economic impact analysis to help teams decide what to do next, not just what might fail.

## 2. BridgeOps Intelligence Layer

This repository is positioned as the BridgeOps Intelligence Layer in the BridgeOps chain:

- Data -> Knowledge -> Intelligence -> Automation

It is intentionally scoped to the Intelligence layer and does not claim to be a full automation platform.

It sits between:

- Data Layer outputs (signals and operating context)
- Knowledge Layer context (maintenance intent and domain practices)
- Future Automation Layer execution pathways

The project emphasizes governance and human-in-the-loop decisions before automated downstream actions.

## 2.1 Repository Purpose (Reviewer View)

This repository is designed so a hiring manager, consulting client, or technical reviewer can quickly validate:

- the operational problem being solved
- the architecture and modular implementation
- reproducible local setup and demo steps
- explainability and economic-impact framing
- where this work fits in a broader BridgeOps portfolio

## 3. Business Problem

Many predictive maintenance initiatives stop at risk scores.

Operations and maintenance teams still need clear answers to:

- Which assets should be prioritized now?
- What action should be taken first?
- What is the likely business impact of acting vs. waiting?

## 4. Why This Is More Than Failure Prediction

This project does not stop at "failure probability = x%."

It provides:

- Health-state interpretation
- Recommendation generation with rationale
- Cost and savings context for prioritization
- Portfolio-level decision support

## 5. Architecture

```text
Public Benchmark + Demo Operational Data
  -> Health-State Classification
  -> Failure Probability + RUL
  -> Recommendation Engine
  -> Economic Impact Layer
  -> Streamlit Dashboard
  -> Automation Preview
```

See [docs/architecture.md](docs/architecture.md) for full detail.

## 6. Dashboard Features

Primary app entrypoint:

- `app/streamlit_app.py`

Dashboard capabilities include:

- single-asset decision view
- portfolio prioritization view
- recommendation rationale
- cost impact and savings indicators
- automation preview panel

## 6.1 Screenshot Placeholders

The current screenshot plan and expected capture list are documented in:

- [docs/images/README.md](docs/images/README.md)

Planned captures:

- Asset decision view
- Portfolio prioritization view
- Economic impact panel
- Automation preview panel

## 7. Health-State Model

Default taxonomy:

- Healthy
- Degraded
- Critical
- Failure

The model uses interpretable transition logic and an explainable score-based mapping to support maintenance decision confidence.

## 8. Recommendation Engine

Rule-based recommendation categories:

- Monitor Normally
- Schedule Inspection
- Schedule Maintenance
- Immediate Review Required

Each recommendation includes priority and explicit rationale.

## 9. Economic Impact Layer

The economic layer provides:

- planned vs reactive maintenance comparison
- per-action cost impact estimates
- portfolio ROI context
- budget-aware prioritization support

## 10. Automation Preview

Automation is intentionally lightweight in this phase:

Risk threshold exceeded
-> Recommendation generated
-> Maintenance review task triggered

This previews the future BridgeOps Automation Layer without converting this project into a workflow automation platform.

## 11. Technical Modeling Reference

The dashboard uses demo industrial assets to provide an intuitive decision-support experience.

The underlying modeling approach is grounded in prior technical work using NASA CMAPSS benchmark data, Markov-based degradation modeling, and comparative ML baselines.

Those artifacts are preserved in:

- `legacy_markov_analysis/`

Reference docs:

- [docs/model_reference.md](docs/model_reference.md)
- [legacy_markov_analysis/README.md](legacy_markov_analysis/README.md)

## 12. How to Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python scripts/generate_demo_data.py
python -m pytest tests/ -v
streamlit run app/streamlit_app.py
```

### Reviewer Demo Steps

1. Generate demo data.
2. Launch the Streamlit app.
3. Open the portfolio view and identify top-risk assets.
4. Open one asset and review health state, risk score, RUL, and recommendation rationale.
5. Review economic-impact context for action prioritization.
6. Open the automation preview and explain human-in-the-loop handoff.

For a talk track and timing, use:

- [docs/demo-runbook.md](docs/demo-runbook.md)

## 13. Repository Structure

```text
/
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── data/
│   ├── health/
│   ├── recommendations/
│   ├── economics/
│   └── automation/
│
├── data/
│   ├── demo/
│   └── raw/
│
├── docs/
│   ├── architecture.md
│   ├── demo_runbook.md
│   ├── model_reference.md
│   └── bridgeops_alignment.md
│
├── legacy_markov_analysis/
│   ├── notebooks/
│   ├── results/
│   ├── models/
│   └── README.md
│
├── tests/
│
├── README.md
├── requirements.txt
└── Dockerfile
```

## 14. Future Enhancements

- calibration against additional real-world asset portfolios
- stronger uncertainty handling for RUL and risk forecasts
- controlled integration with workflow tools for human-reviewed task creation
- expanded explainability artifacts for reliability stakeholders

## Data Framing

This project combines public benchmark degradation modeling and synthetic operational demo data to demonstrate how predictive maintenance insights can be translated into maintenance recommendations.
