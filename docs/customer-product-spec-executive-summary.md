# Predictive Maintenance Decision Intelligence Executive Summary

Language: [EN](customer-product-spec-executive-summary.md) | [DE](customer-product-spec-executive-summary-de.md)


## One-Line Summary

Predictive Maintenance Decision Intelligence turns health and risk signals into explainable maintenance recommendations with clear business impact.

## Why It Matters

Many predictive maintenance programs stop at a score and do not close the action gap.

This product closes that gap by delivering:
- clear recommendation per asset
- rationale behind each recommendation
- cost and downtime impact for prioritization

## What It Does

- models asset health states (Healthy, Degraded, Critical, Failure)
- estimates failure risk and remaining useful life
- applies rule-based decision logic
- quantifies planned vs reactive maintenance economics
- presents results in a dashboard designed for fast prioritization

## Standard Delivery Pattern

The reference implementation uses:
- Python modules for health, recommendation, and economics
- Streamlit dashboard for single-asset and portfolio views
- Plotly for interpretable visualizations
- lightweight tests and demo scripts for repeatable execution

## Typical Customer Inputs

To launch a customer deployment, we request:
- degradation/RUL baseline data (CMAPSS or equivalent)
- machine-state events
- maintenance records
- production context data
- maintenance and cost policy assumptions

## Deployment Options

The product can be deployed as:
- Streamlit app on customer VM
- Docker container on customer infrastructure
- on-prem secure deployment
- hybrid deployment with optional workflow integrations

## Bottom Line

This product helps teams move from prediction-only analytics to practical, auditable maintenance decisions with measurable ROI.
