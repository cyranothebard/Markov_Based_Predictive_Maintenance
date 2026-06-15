# Architecture

## BridgeOps Intelligence Layer

Predictive Maintenance Decision Intelligence sits in the BridgeOps Intelligence Layer between:

- Data Layer (operational pipelines and asset telemetry)
- Knowledge Layer (context and operating practices)
- Automation Layer (future workflow orchestration)

## End-to-End Flow

```text
Public Benchmark + Demo Operational Data
  -> Feature Preparation
  -> Health-State Classification
  -> Failure Probability + RUL Estimation
  -> Rule-Based Recommendation Engine
  -> Economic Impact Quantification
  -> Streamlit Decision Dashboard
  -> Automation Preview Trigger
```

## Core Components

- `app/streamlit_app.py`: primary user interface
- `src/data/`: data loading and normalization utilities
- `src/health/`: health-state taxonomy and transition logic
- `src/recommendations/`: explainable recommendation rules
- `src/economics/`: cost impact and prioritization logic
- `src/automation/`: lightweight automation preview hooks
- `legacy_markov_analysis/`: archived technical benchmark/modeling evidence

## Automation Preview Scope

The current scope is intentionally lightweight:

Risk threshold exceeded
-> Recommendation generated
-> Maintenance review task triggered

This demonstrates direction toward the Automation Layer without turning this project into a full automation platform.
