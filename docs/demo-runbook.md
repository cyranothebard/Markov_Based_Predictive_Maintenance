# Predictive Maintenance Decision Intelligence Demo Runbook

Language: [EN](demo-runbook.md) | [DE](demo-runbook-de.md)


## Purpose

This runbook is written so another presenter can run the demo successfully without prior project context.

It includes:
- setup and pre-flight checks
- recommended storyline for mixed business and technical audiences
- script segments
- common stakeholder questions with practical answers
- failure recovery steps during a live demo

## Demo Objective

The demo should prove three outcomes:

1. Asset health and risk signals are translated into clear maintenance recommendations.
2. Recommendations are explainable through rule trace and state logic.
3. Economic impact (cost and savings) enables actionable prioritization.

## Audience

Optimized for mixed audience:
- business stakeholders (operations leaders, maintenance managers, sponsors)
- technical stakeholders (reliability engineers, data/ML engineers, solution architects)

## Recommended Duration

Total: 15 to 20 minutes.

Suggested timing:
- 3 minutes: business framing
- 4 to 6 minutes: model and recommendation walkthrough
- 4 to 5 minutes: dashboard walkthrough
- 3 to 5 minutes: economics and Q&A

## Pre-Demo Checklist

- Confirm dependencies are installed.
  - `pip install -r requirements.txt`
- Generate demo dataset.
  - `python scripts/generate_demo_data.py`
- Run tests (or at minimum smoke tests).
  - `python -m pytest tests/ -v`
- Run phase demos once.
  - `python scripts/phase2_demo.py`
  - `python scripts/phase3_demo.py`
  - `python scripts/phase4_demo.py`
- Launch dashboard.
  - `streamlit run app/dashboard.py --server.port 8501`
- Confirm both dashboard views load:
  - Single Asset
  - Portfolio

## Live Demo Storyline

Use this sequence to keep the story coherent:

1. Start with the decision gap: prediction alone does not drive maintenance action.
2. Show health-state model and transition logic.
3. Show recommendation logic and explainability trace.
4. Show economic impact and prioritization.
5. Show dashboard and automation preview trigger.
6. Close with business value and deployment path.

## Suggested Opening Script

"This project demonstrates the step many predictive maintenance initiatives miss: converting model outputs into practical decisions. We model health states, estimate failure risk and RUL, apply transparent recommendation logic, and attach economic impact so teams can prioritize confidently."

## Technical Script Segment

"The implementation is structured in layers: health-state classification with Markov transitions, rule-based recommendation generation, and an economic impact layer for reactive-vs-planned tradeoffs. The dashboard surfaces this end-to-end as explainable decision support."

## Business Script Segment

"The value is not another risk chart. The value is recommending the next action, by asset, with rationale and cost implications. That enables faster triage, more consistent planning, and better ROI outcomes."

## Live Walkthrough Sequence

### Step 1: Show project context

Open [README](../README.md) and briefly point to:
- business problem
- layered architecture
- outcome metrics

### Step 2: Run health-state demo

Run:

```bash
python scripts/phase2_demo.py
```

Narrate:
- health states are interpretable
- transition probabilities explain likely progression

### Step 3: Run recommendation demo

Run:

```bash
python scripts/phase3_demo.py
```

Narrate:
- each asset gets one clear recommendation
- recommendation reason is traceable

### Step 4: Run economics demo

Run:

```bash
python scripts/phase4_demo.py
```

Narrate:
- planned vs reactive cost delta
- portfolio ROI and budget-fit planning

### Step 5: Show dashboard

Run:

```bash
streamlit run app/dashboard.py --server.port 8501
```

Walk views in order:
1. Single Asset
2. Portfolio
3. About

### Step 6: Emphasize decisions, not visuals

Narrate for each view:
- what decision this supports
- who should act
- how urgency and value are shown

## Recommended Demo Questions

Use these in order for a low-risk, coherent demo:

1. Which asset should we prioritize first and why?
2. What is the recommended action for Conveyor Drive A?
3. What is the 30-day failure probability and RUL for this asset?
4. What cost impact do we expect if we plan maintenance now?
5. With a EUR 50,000 budget, which assets should we address first?
6. Which recommendations are Priority 4 and 5?

## Common Questions and Suggested Answers

### Is this a machine learning model or rules engine?

Suggested answer:
"It is both: model-based health/risk estimation plus rule-based decision logic for transparent actions."

### Why not use a black-box model for higher accuracy?

Suggested answer:
"This implementation prioritizes explainability for operational trust and governance."

### Is this production-ready?

Suggested answer:
"It is portfolio/pilot ready with modular architecture, tests, and repeatable demos. Production hardening is a planned next step."

### Does this automate maintenance directly?

Suggested answer:
"No autonomous actions in this phase. It provides human-reviewed recommendations and an automation preview trigger path."

### Can this run in a restricted customer environment?

Suggested answer:
"Yes. It supports VM, Docker, and on-prem secure deployment patterns."

## Recovery Playbook (If Demo Breaks)

### Data file missing

Actions:
- rerun `python scripts/generate_demo_data.py`
- verify output exists in [data/demo](../data/demo)

### Tests failing unexpectedly

Actions:
- run `python -m pytest tests/test_health_state_model.py -v`
- run `python -m pytest tests/test_recommendation_engine.py -v`
- run `python -m pytest tests/test_cost_model.py -v`

### Dashboard fails to launch

Actions:
- use different port: `streamlit run app/dashboard.py --server.port 8510`
- confirm current directory is repository root
- confirm dependencies installed from [requirements.txt](../requirements.txt)

### Dashboard view looks empty

Actions:
- confirm demo data exists
- rerun generation script
- relaunch Streamlit app

## Handoff Checklist for a Substitute Presenter

1. Generate demo data and run at least one phase demo.
2. Launch dashboard and verify both core views.
3. Follow standard storyline order.
4. Keep focus on decision quality and business impact.
5. Use the common Q&A responses to avoid overclaiming.
6. End with deployment options and next implementation steps.

## Demo Close Script

"Predictive maintenance creates value only when it drives action. This solution closes the decision gap by pairing explainable risk insight with recommended actions and economic impact, so teams can prioritize confidently and act faster."
