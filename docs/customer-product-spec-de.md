# Predictive Maintenance Decision Intelligence Kundenspezifikation

Language: [EN](customer-product-spec.md) | [DE](customer-product-spec-de.md)


## Dokumentset

Dies ist die technische Hauptspezifikation (DE).

Begleitdokumente:
- [Executive Summary (DE)](customer-product-spec-executive-summary-de.md)
- [Sales Overview (DE)](customer-product-spec-sales-de.md)
- [Master Spec (EN)](customer-product-spec.md)

## Zweck

Dieses Dokument beschreibt das standardisierte Implementierungsmodell fuer Predictive Maintenance Decision Intelligence in Kundenumgebungen.

Es umfasst:
- Referenzarchitektur
- Datenanforderungen
- Standards fuer Health-State, Empfehlungen und Wirtschaftlichkeit
- Deployment-Optionen und Trade-offs
- Einfuehrungs- und Go-Live-Kriterien

## Produktzusammenfassung

Predictive Maintenance Decision Intelligence ist die BridgeOps Intelligence Layer Loesung, die operative und Degradationsdaten in erklaerbare Wartungsempfehlungen ueberfuehrt.

Kernbausteine:
- interpretierbare Health-State-Modellierung
- Failure-Risk und RUL-Schaetzung
- regelbasierte Empfehlungsgenerierung
- Economic-Impact- und Priorisierungslogik
- Operator-first Dashboard

## Standardarchitektur

```text
Operational + Degradation Data
  -> Data Preparation
  -> Health State Layer (Markov)
  -> Decision Intelligence Layer (Rules)
  -> Economic Impact Layer (Cost/ROI)
  -> Dashboard + Automation Preview
```

## Health-State-Standard (Phase 2)

### Taxonomie
- Healthy
- Degraded
- Critical
- Failure

### Score-Baender (Default)
- Healthy: 80-100
- Degraded: 60-79
- Critical: 30-59
- Failure: <30

### Referenz-Transition-Matrix

```text
P = [
  [0.84, 0.13, 0.02, 0.01],
  [0.00, 0.76, 0.19, 0.05],
  [0.00, 0.00, 0.62, 0.38],
  [0.00, 0.00, 0.00, 1.00]
]
```

## Decision-Intelligence-Standard (Phase 3)

### Inputs
- Failure Probability
- Health Score
- Predicted RUL
- Transition Risk in Richtung Critical/Failure

### Empfehlungstaxonomie
- Monitor Normally
- Schedule Inspection
- Schedule Maintenance
- Immediate Review Required

### Default-Logik
- Monitor Normally: niedriger Risk + Healthy
- Schedule Inspection: moderater Risk oder Degraded
- Schedule Maintenance: hoher Risk + sinkende RUL
- Immediate Review Required: kritischer Schwellwert ueberschritten

## Economic-Impact-Standard (Phase 4)

### Referenzkosten
- Reactive Repair: EUR 25,000
- Planned Maintenance: EUR 8,000
- Baseline Savings Delta: EUR 17,000

### Pflicht-Outputs
- planned vs reactive Vergleich
- Cost Delta pro Empfehlung
- Downtime-Risiko
- Portfolio-ROI und Payback-Sicht

## Dashboard-Standard (Phase 5)

Pflicht-Panels:
1. Asset Overview
2. Prediction Panel
3. Recommendation Panel
4. Automation Preview

UX-Grundregeln:
- Empfehlung zuerst, Metriken danach
- Rationale pro Empfehlung sichtbar
- Risiko farbcodiert
- Top-Risiko-Assets <30 Sekunden identifizierbar

## Customer Intake

### Business Inputs
- Pilot-Scope (Site, Linie, Asset-Familie)
- erwartete Entscheidungsergebnisse
- Nutzerrollen
- Reporting-Takt

### Operational Inputs
- Asset-Hierarchie
- Wartungseskalationsregeln
- Downtime-Bewertungsannahmen

### Technical Inputs
- Quellsysteme und Zugriff
- Update-Frequenzen
- Historie/Backfill
- Deployment-Restriktionen

### Governance Inputs
- Recommendation Ownership
- Threshold Override Policy
- Audit/Logging Anforderungen

## Deployment-Optionen

1. Streamlit auf VM
2. Docker Deployment
3. On-prem Secure Deployment
4. Hybrid mit optionalen Workflow-Integrationen

## Implementierungsphasen

### A: Discovery
- Scope und Dateninventar
- Akzeptanzkriterien abstimmen

### B: Modell + Empfehlung
- Health-State Baseline
- Rule Engine Baseline
- Explainability-Trace

### C: Economic + Portfolio
- Kostenmodell kalibrieren
- Priorisierung und Budgetfit

### D: Dashboard + Pilot
- Dashboard-Rollout
- Runbook-basierte Abnahme
- Adoption/Feedback Report

## Go-Live-Kriterien

- Datenabdeckung fuer vereinbarte Assets
- Empfehlungen fachlich validiert
- Kostenannahmen mit Operations/Finance abgestimmt
- Dashboard-Walkthrough erfolgreich
- Support-/Ownership-Modell dokumentiert
