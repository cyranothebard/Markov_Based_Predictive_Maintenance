# Predictive Maintenance Decision Intelligence Demo Runbook (DE)

Language: [EN](demo-runbook.md) | [DE](demo-runbook-de.md)


## Zweck

Dieses Runbook ermoeglicht eine sichere Demo-Durchfuehrung ohne Vorwissen.

Es beinhaltet:
- Setup- und Preflight-Checks
- empfohlene Storyline fuer Business und Technik
- Sprechsegmente
- typische Fragen mit Antworten
- Recovery-Schritte bei Live-Problemen

## Demo-Ziel

Die Demo soll drei Ergebnisse belegen:

1. Health- und Risk-Signale werden in klare Wartungsempfehlungen uebersetzt.
2. Empfehlungen sind ueber Rule Trace und State-Logik erklaerbar.
3. Economic Impact ermoeglicht priorisierbare Entscheidungen.

## Pre-Demo-Checkliste

- Dependencies installieren:
  - `pip install -r requirements.txt`
- Demo-Daten erzeugen:
  - `python scripts/generate_demo_data.py`
- Tests ausfuehren:
  - `python -m pytest tests/ -v`
- Demo-Skripte pruefen:
  - `python scripts/phase2_demo.py`
  - `python scripts/phase3_demo.py`
  - `python scripts/phase4_demo.py`
- Dashboard starten:
  - `streamlit run app/dashboard.py --server.port 8501`

## Storyline

1. Entscheidungsluecke: Prediction ohne Action.
2. Health-State und Transition-Logik.
3. Empfehlungsgenerierung mit Rationale.
4. Economic Impact und Portfolio-Priorisierung.
5. Dashboard + Automation Preview.

## Live-Ablauf

### Schritt 1: Projektkontext
- [README](../README.md) kurz zeigen

### Schritt 2: Health-State Demo
```bash
python scripts/phase2_demo.py
```

### Schritt 3: Recommendation Demo
```bash
python scripts/phase3_demo.py
```

### Schritt 4: Economic Demo
```bash
python scripts/phase4_demo.py
```

### Schritt 5: Dashboard
```bash
streamlit run app/dashboard.py --server.port 8501
```

Seitenfolge:
1. Single Asset
2. Portfolio
3. About

## Typische Fragen

### Ist das vollautomatische Wartungssteuerung?
Nein. Human-in-the-loop Decision Support mit Automation Preview.

### Warum regelbasiert statt Black Box?
Fuer Nachvollziehbarkeit, Vertrauen und Governance.

### Ist das production-ready?
Pilot-/portfolio-ready mit modularem Aufbau, Tests und reproduzierbarer Demo.

## Recovery Playbook

### Demo-Daten fehlen
- `python scripts/generate_demo_data.py`

### Tests schlagen fehl
- Einzeltests pro Modul ausfuehren

### Dashboard startet nicht
- alternativer Port: `--server.port 8510`
- Projektroot und Dependencies pruefen

## Demo-Close

"Predictive Maintenance erzeugt nur dann Wert, wenn aus Risiko konkrete Handlung wird. Diese Loesung schliesst diese Luecke mit erklaerbaren Empfehlungen und wirtschaftlicher Priorisierung."
