# Predictive Maintenance Decision Intelligence Customer Product Specification

Language: [EN](customer-product-spec.md) | [DE](customer-product-spec-de.md)


## Document Set

This is the master technical specification.

Companion versions:
- [Executive Summary](customer-product-spec-executive-summary.md)
- [Sales Overview](customer-product-spec-sales.md)

## Purpose

This document defines the standardized implementation model for delivering Predictive Maintenance Decision Intelligence to a customer.

It covers:
- reference architecture
- customer data requirements
- health-state and recommendation standards
- deployment options and tradeoffs
- onboarding and implementation checkpoints

## Product Summary

Predictive Maintenance Decision Intelligence is a BridgeOps Intelligence Layer product that transforms operational and degradation data into explainable maintenance recommendations.

It connects technical model outputs to business decisions by combining:
- interpretable health-state modeling
- failure-risk and RUL estimation
- rule-based recommendation logic
- economic impact and prioritization
- operator-first dashboard workflows

## Standardized Architecture

```text
Operational + Degradation Data
  -> Data Preparation
  -> Health State Layer (Markov)
  -> Decision Intelligence Layer (Rules)
  -> Economic Impact Layer (Cost/ROI)
  -> Dashboard + Automation Preview
```

### Architecture Principles

1. Recommendation first, metrics second.
2. Explainability over black-box performance.
3. Every non-trivial recommendation includes cost impact.
4. Human-in-the-loop decision support, not autonomous maintenance.
5. Portfolio prioritization must be explicit and auditable.

## Required Customer Data Domains

### Domain 1: Asset Degradation / RUL Baseline

Preferred source:
- NASA CMAPSS or equivalent benchmark/production degradation data

Expected fields include:
- asset_id or unit_id
- cycle or runtime index
- degradation-relevant sensor features
- RUL or failure horizon label (if available)

### Domain 2: Machine State Events

Expected fields include:
- event_id
- line_id or asset_id
- machine_state
- event start/end timestamps
- duration

### Domain 3: Maintenance Records

Expected fields include:
- work_order_id
- maintenance_type (preventive/corrective)
- failure_category
- start/end timestamps
- duration
- downtime flag

### Domain 4: Production Context (ERP)

Expected fields include:
- order_id
- line_id
- order_date
- planned_units
- actual_units
- attainment percent

## Health-State Modeling Standard (Phase 2)

### State Taxonomy

- Healthy
- Degraded
- Critical
- Failure

### Score Bands (default)

- Healthy: 80-100
- Degraded: 60-79
- Critical: 30-59
- Failure: <30

### Markov Transition Matrix (reference)

```text
P = [
  [0.84, 0.13, 0.02, 0.01],
  [0.00, 0.76, 0.19, 0.05],
  [0.00, 0.00, 0.62, 0.38],
  [0.00, 0.00, 0.00, 1.00]
]
```

## Decision Intelligence Standard (Phase 3)

### Inputs

- Failure probability (time window)
- Health score (0-100)
- Predicted RUL
- Transition risk to Critical/Failure

### Recommendation Taxonomy

- Monitor Normally
- Schedule Inspection
- Schedule Maintenance
- Immediate Review Required

### Rule Logic (default)

- Monitor Normally: low risk + Healthy + high health score
- Schedule Inspection: moderate risk or Degraded
- Schedule Maintenance: high risk with declining RUL
- Immediate Review Required: critical threshold exceeded

## Economic Impact Standard (Phase 4)

### Reference Cost Model

- Reactive Repair Cost: EUR 25,000
- Planned Maintenance Cost: EUR 8,000
- Potential Savings: EUR 17,000 (base delta)

### Required Outputs

- planned vs reactive cost comparison
- cost delta per recommendation
- downtime risk estimate
- portfolio-level ROI and payback summary

## Dashboard Standard (Phase 5)

### Required Panels

1. Asset Overview
2. Prediction Panel
3. Recommendation Panel
4. Automation Preview

### UX Rules

- recommendation and priority visible at first glance
- rationale always visible or expandable
- risk color coding (Low, Moderate, High, Critical)
- top risky assets identifiable in under 30 seconds

## Customer Intake Requirements

### Business Inputs

- pilot scope (site, line, asset family)
- decision outcomes expected
- consumer roles (maintenance planner, reliability engineer, ops lead)
- reporting cadence

### Operational Inputs

- asset hierarchy and naming
- health-state interpretation policy
- maintenance escalation policy
- downtime valuation assumptions

### Technical Inputs

- source systems and access method
- data refresh frequency
- historical backfill window
- deployment constraints (VM, container, on-prem)

### Governance Inputs

- recommendation owner and approval policy
- threshold override policy
- model/version control expectations
- audit and logging requirements

## Deployment Options

### Option 1: Streamlit on Customer VM

Best for:
- quick pilots
- low operational complexity

### Option 2: Docker Deployment

Best for:
- standardized environments
- repeatable releases

### Option 3: On-Prem Secure Deployment

Best for:
- restricted networks
- controlled access environments

### Option 4: Hybrid with Optional Workflow Integrations

Best for:
- keeping decision intelligence local while integrating ticket/workflow systems

## Recommended Defaults

For most first implementations:
- Streamlit dashboard + Python module backend
- CSV/Parquet data exchange for pilot phase
- rule-based recommendation engine before advanced automation
- explicit economic impact on every high-priority recommendation

## Implementation Phases

### Phase A: Discovery and Scoping

Deliverables:
- asset/use-case scope
- data inventory and mapping
- acceptance criteria alignment

### Phase B: Modeling and Recommendation Baseline

Deliverables:
- health-state model
- recommendation rule baseline
- explainability trace

### Phase C: Economic and Portfolio Layer

Deliverables:
- cost model calibration
- ROI/prioritization outputs
- budget-constrained action ranking

### Phase D: Dashboard and Pilot Adoption

Deliverables:
- operator dashboard rollout
- demo runbook execution
- adoption and feedback report

## Go-Live Criteria

Must be true before production recommendation usage:
- data coverage for agreed assets and domains
- state/recommendation outputs validated with maintenance team
- economic assumptions validated with operations/finance
- dashboard behavior validated in stakeholder walkthrough
- support and ownership model documented
