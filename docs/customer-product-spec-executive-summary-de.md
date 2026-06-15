# Predictive Maintenance Decision Intelligence Executive Summary (DE)

Language: [EN](customer-product-spec-executive-summary.md) | [DE](customer-product-spec-executive-summary-de.md)


## Kurzfassung

Predictive Maintenance Decision Intelligence wandelt Health- und Risk-Signale in erklaerbare Wartungsempfehlungen mit klarem Business Impact um.

## Warum das wichtig ist

Viele Predictive-Maintenance-Programme enden bei einem Risikowert und schliessen die Handlungsluecke nicht.

Dieses Produkt schliesst diese Luecke durch:
- klare Empfehlung pro Asset
- nachvollziehbare Begruendung je Empfehlung
- Kosten- und Downtime-Auswirkung zur Priorisierung

## Was das Produkt leistet

- modelliert Asset-Health-States (Healthy, Degraded, Critical, Failure)
- schaetzt Failure-Risk und Remaining Useful Life
- wendet regelbasierte Decision-Logik an
- quantifiziert planned vs reactive Wartungskosten
- visualisiert Ergebnisse in einem prioritetsorientierten Dashboard

## Standard-Delivery-Pattern

- Python-Module fuer Health, Recommendation und Economics
- Streamlit-Dashboard fuer Asset- und Portfolio-Sicht
- Plotly-Visualisierungen
- leichte Testabdeckung und Demo-Skripte fuer Wiederholbarkeit

## Typische Kundeneingaben

- Degradations-/RUL-Basisdaten (CMAPSS oder aequivalent)
- Maschinenzustandsereignisse
- Wartungsdaten
- Produktionskontext
- Kosten- und Eskalationsannahmen

## Deployment-Optionen

- Streamlit auf Kundensystem (VM)
- Docker auf Kundensystem
- on-prem secure deployment
- hybrides Modell mit optionaler Workflow-Anbindung

## Ergebnis

Teams bewegen sich von prediction-only Analytics hin zu praktischen, auditierten Wartungsentscheidungen mit messbarem ROI.
