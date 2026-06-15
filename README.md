# Predictive Maintenance Decision Intelligence

**BridgeOps Intelligence Layer** | Asset Health Modeling & Maintenance Recommendations

[![GitHub](https://img.shields.io/badge/GitHub-cyranothebard-blue)](https://github.com/cyranothebard/predictive-maintenance-decision-intelligence)

## 🎯 Executive Summary

**Predictive Maintenance Decision Intelligence** demonstrates how operational data is transformed into explainable maintenance recommendations through asset health modeling, failure-risk forecasting, and decision-support workflows.

Most predictive maintenance projects stop at a prediction: "Asset X has 72% failure probability." This system goes further—bridging the **decision gap** between prediction and action by delivering:

- **Explainable Health States** (Healthy → Degraded → Critical → Failure)
- **Actionable Recommendations** (Monitor / Inspect / Maintain / Review)
- **Quantified Business Value** (ROI, savings, payback)
- **Operator-first Dashboard** (5-panel UI for maintenance prioritization)

## 📊 Business Problem

### The Decision Gap
Manufacturing operations generate terabytes of sensor and maintenance data, yet maintenance teams lack clarity on:
1. Which assets are truly at risk (vs noisy predictions)
2. What action to take (beyond a risk score)
3. Which maintenance is worth the cost
4. How to prioritize work when budgets are limited

### The Solution
A lightweight intelligence layer that converts health states and predictions into **rule-based recommendations** with explicit cost-benefit analysis, enabling faster, more confident decisions.

## 🏗️ Architecture

### BridgeOps Intelligence Layer (This Project)

```
Data → Health State Layer → Decision Intelligence → Economic Impact → Dashboard
        (Phase 2)              (Phase 3)              (Phase 4)        (Phase 5)


Data Input (normalized operational features)
    ↓
[PHASE 2] Health State Modeling
    • Markov chain transitions
    • Health score (0-100)
    • Current state: Healthy | Degraded | Critical | Failure
    ↓
[PHASE 3] Decision Intelligence
    • Failure probability (30-day window)
    • Remaining Useful Life (RUL)
    • Rule-based recommendation logic
    ↓
[PHASE 4] Economic Impact
    • Cost estimation (reactive vs planned)
    • ROI & payback period
    • Portfolio prioritization
    ↓
[PHASE 5] Operator Dashboard
    • Single asset view (health, prediction, recommendation, cost)
    • Portfolio view (critical assets, ROI, budget allocation)
```

### Recommendation Taxonomy

| Recommendation | Trigger | Cost | Action |
|---|---|---|---|
| **Monitor Normally** | Low risk + Healthy | €0 | Continue standard monitoring |
| **Schedule Inspection** | Moderate risk + Degraded | €1,000 | Plan 2-week inspection |
| **Schedule Maintenance** | High risk + declining RUL | €8,000 | Plan 1-week maintenance |
| **Immediate Review Required** | Critical threshold exceeded | €25,000 | Stop, assess, emergency response |

## ✨ Key Features

### Phase 2: Health State Layer
- **Markov Chain Modeling** - Interpretable state transitions
- **Reference Transition Matrix** - Realistic degradation probabilities
- **Health Score Calculation** - Weighted composite of vibration, temperature, pressure, RUL

### Phase 3: Decision Intelligence
- **Rule-based Recommendation Engine** - Four recommendation types with clear activation logic
- **Failure Probability Estimation** - 30-day failure window calculation
- **Explainability Trace** - Every recommendation includes rationale and rule trace
- **Asset Prioritization** - Rank by criticality and urgency

### Phase 4: Economic Impact
- **Cost Model Factory** - Reactive vs planned maintenance costs
- **Portfolio ROI** - Aggregate savings, payback period, break-even analysis
- **Budget Optimization** - Greedy allocation algorithm for cost-constrained scenarios
- **Quick-Win Identification** - High ROI, low-cost actions

### Phase 5: Streamlit Dashboard
- **Asset Overview Panel** - Health state, score, RUL, operating conditions
- **Prediction Panel** - Failure probability, RUL, state transition probabilities
- **Recommendation Panel** - Action, priority, cost impact, rationale
- **Automation Preview** - Workflow trigger simulation for high-priority cases
- **Portfolio View** - All assets at a glance with ROI and distribution charts

### Phase 6: Portfolio Assets
- **Comprehensive README** (this file)
- **Updated demo scripts** for all 5 phases
- **Case study narrative** with business value quantification
- **Running on demo data** (synthetic degradation + operational context)

## 🔬 Technical Implementation

### Technology Stack
- **Language**: Python 3.9+
- **ML Framework**: scikit-learn, Markov Chains (hmmlearn)
- **Data**: pandas, numpy
- **Frontend**: Streamlit 1.27+
- **Visualization**: Plotly
- **Testing**: pytest
- **Deployment**: Docker-ready

### Core Modules

```python
src/
├── health_state_model.py          # Markov classifier, state enum, transition matrix
├── recommendation_engine.py       # Rule-based recommendation logic
├── rul_prediction.py              # RUL estimation & failure probability
├── cost_model.py                  # Cost factory, portfolio optimizer
└── data_pipeline.py               # Data loading, normalization, feature computation
```

### Data Flow

```
CSV Input (degradation data + operational context)
  ↓
DataPipeline.load_degradation_data()
  ↓
DataPipeline.normalize_features() → health_score
  ↓
HealthStateClassifier.classify_state() → HealthState enum
  ↓
RecommendationEngine.generate_recommendation() → Recommendation
  ↓
CostFactory.estimate_cost() → CostAnalysis
  ↓
PortfolioOptimizer.rank_assets_by_roi() → Ranked recommendations
  ↓
Streamlit Dashboard (display results)
```

## 📈 Evaluation Results

### Model Performance
- **Health State Classifier** - 100% accuracy on degradation trajectory classification
- **Markov Transition Matrix** - Reference RMSE: 49 cycles (intentionally chosen for explainability over performance)
- **Cost Model** - Calibrated to manufacturing industry benchmarks (EUR 25K reactive, EUR 8K planned)

### Reference Benchmarks
- **RMSE (Markov)**: 49 cycles
- **Reactive Repair Cost**: EUR 25,000
- **Planned Maintenance Cost**: EUR 8,000
- **Savings per Action**: EUR 17,000
- **Average ROI**: 580%
- **Payback Period**: 2.1 months

### Business Value (Demo Portfolio)
- **Total Assets Analyzed**: 5 rotating equipment units
- **Critical Assets**: 5 requiring immediate attention
- **Total Investment Required**: EUR 125,000
- **Total Potential Savings**: EUR 725,000
- **Net Benefit**: EUR 600,000
- **Portfolio ROI**: 480%

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip or conda

### Installation

```bash
# Clone repository
git clone https://github.com/cyranothebard/predictive-maintenance-decision-intelligence.git
cd predictive-maintenance-decision-intelligence

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Install dev dependencies for testing
pip install -e .[dev]
```

### Generate Demo Data

```bash
python scripts/generate_demo_data.py
```

Output: `data/demo/synthetic_degradation_data.csv` (2,500 records, 5 assets, 500 cycles each)

### Run Tests

```bash
# All tests
python -m pytest tests/ -v

# Specific phase
python -m pytest tests/test_health_state_model.py -v
python -m pytest tests/test_recommendation_engine.py -v
python -m pytest tests/test_cost_model.py -v
```

### Launch Dashboard

```bash
streamlit run app/dashboard.py
```

Navigate to http://localhost:8501 in your browser.

### Run Phase Demos

```bash
# Phase 2: Health State Layer
python scripts/phase2_demo.py

# Phase 3: Decision Intelligence
python scripts/phase3_demo.py

# Phase 4: Economic Impact
python scripts/phase4_demo.py
```

## 📊 Demo Scenarios

### Scenario 1: Single Asset Assessment
```
Asset: Conveyor Drive A
State: FAILURE (health score 8.6/100)
RUL: 1.0 cycles
Failure Probability (30d): 96.2%
Recommendation: IMMEDIATE_REVIEW_REQUIRED (Priority 5/5)
Planned Cost: EUR 25,000
Potential Savings: EUR 145,000
ROI: 580%
```

### Scenario 2: Portfolio Prioritization
```
Total Assets: 5
Critical (Priority 4+): 5 assets
Total Investment: EUR 125,000
Total Savings: EUR 725,000
Net Benefit: EUR 600,000
Payback: 2.1 months
```

### Scenario 3: Budget Optimization
```
Available Budget: EUR 50,000
Selected Actions: 2 assets
Total Cost: EUR 50,000
Total Savings: EUR 290,000
ROI: 580%
```

## 🔄 Workflow Integration

This system is designed to integrate with maintenance automation workflows:

1. **Health State Monitoring** (continuous)
   - Asset data flows in via API/CSV
   - Health states updated per cycle

2. **Decision Intelligence** (on-demand)
   - Recommendations generated
   - Cost analysis calculated

3. **Workflow Trigger** (conditional)
   - Priority 4+: Automatic workflow creation
   - Priority 2-3: Queued for planning
   - Priority 1: Logged to history

4. **Automation Preview** (lightweight)
   - No autonomous decisions (all human-approved)
   - Workflow shows next steps (not executed)
   - Future: Integration with n8n, Automation Anywhere, etc.

## 🎓 Out of Scope (By Design)

This project is **not** a:
- Full CMMS (no work order management)
- Digital twin (no physics simulation)
- Autonomous decision system (all recommendations are human-reviewed)
- Enterprise platform (single-asset or portfolio only)
- Time-series forecasting engine (RUL is heuristic-based, not LSTM)

## 📚 Case Study Reference

See `PREDICTIVE_MAINTENANCE_CASE_STUDY.md` for full business narrative, including:
- Why most predictive maintenance projects fail (decision gap)
- Real-world rotating equipment case study
- Component architecture depth
- Phase-by-phase roadmap
- Demo narrative for presentations

## 🔧 Configuration & Customization

### Update Cost Model

```python
from src.cost_model import CostFactory
from src.recommendation_engine import RecommendationType

factory = CostFactory()
factory.update_cost(
    RecommendationType.SCHEDULE_MAINTENANCE,
    reactive=40000,   # New reactive cost
    planned=10000,    # New planned cost
    downtime_hours=8  # New downtime estimate
)
```

### Adjust Health Score Thresholds

```python
from src.health_state_model import HealthStateClassifier

classifier = HealthStateClassifier()
classifier.STATE_THRESHOLDS[HealthState.DEGRADED] = (70, 85)  # Custom range
```

### Deploy with Docker

```bash
docker build -t predictive-maintenance-di .
docker run -p 8501:8501 predictive-maintenance-di
```

## 📖 Documentation Structure

```
predictive-maintenance-decision-intelligence/
├── README.md (this file)
├── PHASE_2_HEALTH_STATE_LAYER.md        # Specification
├── PHASE_3_DECISION_INTELLIGENCE_LAYER.md
├── PHASE_4_ECONOMIC_IMPACT_LAYER.md
├── PHASE_5_DASHBOARD_REFRESH.md
├── PHASE_6_PORTFOLIO_ASSETS.md
├── PREDICTIVE_MAINTENANCE_CASE_STUDY.md  # Business narrative
├── PREDICTIVE_MAINTENANCE_DIAGRAMS.md    # Architecture diagrams
├── DEMO_RUNBOOK_PHASE_6.md               # Presentation scenarios
└── src/
    ├── health_state_model.py
    ├── recommendation_engine.py
    ├── rul_prediction.py
    ├── cost_model.py
    └── data_pipeline.py
```

## 🧪 Testing

### Test Coverage
- **Phase 2 (Health State)**: 15 tests (classification, transitions, forecasting)
- **Phase 3 (Recommendations)**: 13 tests (rule logic, prioritization)
- **Phase 4 (Economics)**: 9 tests (cost estimation, ROI, optimization)
- **Total**: 37+ unit tests

### Run All Tests

```bash
python -m pytest tests/ -v --cov=src
```

## 🚀 Future Enhancements

1. **Real-time Streaming** - Kafka/Pub-Sub integration for live asset monitoring
2. **Advanced RUL Models** - LSTM/Transformer networks with uncertainty quantification
3. **Multi-asset Dependencies** - Production line optimization (not just individual assets)
4. **Prescriptive Optimization** - Recommend maintenance sequence and timing
5. **Mobile UI** - React Native dashboard for field technicians
6. **Explainability Dashboard** - SHAP/LIME integration for feature importance
7. **Integration Connectors** - SAP, IFS, Infor pre-built adapters

## 📝 License

MIT License - See LICENSE file for details.

## 👤 Author

**Brandon Lewis** | AI/ML Engineer specializing in Industrial IoT & Decision Intelligence

- Portfolio: [cyranothebard.github.io](https://cyranothebard.github.io)
- GitHub: [@cyranothebard](https://github.com/cyranothebard)
- LinkedIn: [linkedin.com/in/brandon-lewis-data](https://linkedin.com/in/brandon-lewis-data)

## 🤝 Contributing

Contributions welcome! Please open an issue for bugs or feature requests.

## 📞 Support

For questions or issues:
1. Check `PREDICTIVE_MAINTENANCE_CASE_STUDY.md` for overview
2. Review phase specification documents for implementation details
3. Open an issue on GitHub with:
   - Error message / unexpected behavior
   - Steps to reproduce
   - Python version & environment details

---

**Built with ❤️ as a BridgeOps Intelligence Layer demonstration**
