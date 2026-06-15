"""
Streamlit Dashboard - Phase 5 Deliverable

Operator-first dashboard for maintenance decision support.

Panels:
1. Asset Overview (health state, scores, risk)
2. Prediction Panel (failure probability, RUL, transitions)
3. Recommendation Panel (action, priority, rationale, cost)
4. Automation Preview (workflow trigger simulation)
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_pipeline import DataPipeline
from src.health_state_model import HealthStateClassifier, HealthState
from src.recommendation_engine import RecommendationEngine
from src.cost_model import CostFactory, PortfolioOptimizer
from src.rul_prediction import RULPredictor


# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance Decision Intelligence",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Color mapping for health states
STATE_COLORS = {
    HealthState.HEALTHY: "#28a745",      # Green
    HealthState.DEGRADED: "#ffc107",     # Yellow
    HealthState.CRITICAL: "#fd7e14",     # Orange
    HealthState.FAILURE: "#dc3545"       # Red
}

STATE_EMOJIS = {
    HealthState.HEALTHY: "🟢",
    HealthState.DEGRADED: "🟡",
    HealthState.CRITICAL: "🔴",
    HealthState.FAILURE: "⚫"
}


@st.cache_resource
def load_data():
    """Load and cache data."""
    pipeline = DataPipeline()
    try:
        pipeline.load_degradation_data()
        return pipeline
    except FileNotFoundError:
        st.error("❌ Could not load demo data. Run `python scripts/generate_demo_data.py` first.")
        st.stop()


@st.cache_resource
def initialize_models():
    """Initialize ML models."""
    return {
        'classifier': HealthStateClassifier(),
        'recommendation_engine': RecommendationEngine(),
        'cost_factory': CostFactory(),
        'optimizer': PortfolioOptimizer(CostFactory()),
        'predictor': RULPredictor()
    }


def display_asset_overview(asset_data, state, health_score):
    """Display asset overview panel."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Asset ID", asset_data['asset_id'])
    
    with col2:
        state_emoji = STATE_EMOJIS[state]
        st.metric("Health State", f"{state_emoji} {state.name}", 
                 f"Score: {health_score:.1f}/100")
    
    with col3:
        st.metric("RUL", f"{asset_data['rul']:.1f} cycles")
    
    with col4:
        st.metric("Operating Hours", f"{asset_data['operating_hours']:.0f} hrs")


def display_features(asset_data):
    """Display asset features."""
    st.subheader("📊 Current Operating Conditions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Vibration", f"{asset_data['vibration']:.2f} mm/s")
    
    with col2:
        st.metric("Temperature", f"{asset_data['temperature']:.1f}°C")
    
    with col3:
        st.metric("Pressure", f"{asset_data['pressure']:.1f} bar")


def display_prediction_panel(models, asset_data, state):
    """Display prediction panel."""
    st.subheader("📈 Failure Prediction")
    
    # Estimate failure probability
    failure_prob = models['recommendation_engine'].estimate_failure_probability(
        asset_data['rul'], asset_data['health_score'], window_days=30
    )
    
    # Create columns for metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Failure Probability (30d)", 
                 f"{failure_prob*100:.1f}%",
                 delta=f"{failure_prob*100-10:.1f}% vs baseline")
    
    with col2:
        st.metric("Predicted RUL", 
                 f"{asset_data['rul']:.1f} cycles")
    
    with col3:
        st.metric("Remaining Life %", 
                 f"{min(asset_data['rul']/500*100, 100):.1f}%")
    
    # Transition probabilities
    state_probs = models['classifier'].get_transition_probabilities(state)
    
    st.write("**Next State Probabilities:**")
    prob_df = pd.DataFrame([
        {'State': s.name, 'Probability': f"{p*100:.1f}%"}
        for s, p in state_probs.items()
    ])
    
    # Visualize transition probabilities
    fig = go.Figure(data=[
        go.Bar(
            x=[s.name for s in state_probs.keys()],
            y=[p*100 for p in state_probs.values()],
            marker=dict(color=[STATE_COLORS[s] for s in state_probs.keys()]),
            text=[f"{p*100:.1f}%" for p in state_probs.values()],
            textposition="auto"
        )
    ])
    fig.update_layout(
        title="State Transition Probabilities",
        xaxis_title="Next State",
        yaxis_title="Probability (%)",
        height=300,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)


def display_recommendation_panel(models, asset_data, state, health_score):
    """Display recommendation panel."""
    st.subheader("🎯 Maintenance Recommendation")
    
    # Generate recommendation
    failure_prob = models['recommendation_engine'].estimate_failure_probability(
        asset_data['rul'], health_score
    )
    
    rec = models['recommendation_engine'].generate_recommendation(
        asset_id=asset_data['asset_id'],
        current_state=state,
        health_score=health_score,
        failure_probability=failure_prob,
        rul_cycles=asset_data['rul']
    )
    
    # Get cost analysis
    cost = models['cost_factory'].estimate_cost(
        asset_data['asset_id'], rec.recommendation_type
    )
    
    # Display recommendation
    col1, col2, col3 = st.columns(3)
    
    with col1:
        priority_stars = "⭐" * rec.priority_level + "☆" * (5 - rec.priority_level)
        st.write(f"**Priority:** {priority_stars}")
    
    with col2:
        st.write(f"**Type:** {rec.recommendation_type.name}")
    
    with col3:
        st.write(f"**Est. Cost:** EUR {rec.estimated_cost_impact_eur:,.0f}")
    
    # Rationale
    st.write(f"**Rationale:** {rec.reason}")
    
    # Cost impact
    st.write("**Economic Impact:**")
    eco_col1, eco_col2, eco_col3 = st.columns(3)
    
    with eco_col1:
        st.metric("Planned Cost", f"EUR {cost.planned_cost:,.0f}")
    
    with eco_col2:
        st.metric("Reactive Cost", f"EUR {cost.reactive_cost:,.0f}")
    
    with eco_col3:
        st.metric("Potential Savings", f"EUR {cost.potential_savings:,.0f}")
    
    # Action
    st.info(f"💡 **Suggested Action:** {rec.suggested_action}")
    
    return rec, cost


def display_automation_preview(rec):
    """Display automation preview panel."""
    st.subheader("🤖 Automation Preview")
    
    if rec.priority_level >= 4:
        st.write("**High-priority recommendation → Workflow trigger available**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"Workflow: Maintenance Review")
        
        with col2:
            st.write(f"Status: Ready to trigger")
        
        # Simulation
        if st.button(f"Simulate Workflow Trigger for {rec.asset_id}"):
            st.success(f"✓ Workflow triggered for {rec.asset_id}")
            st.info(f"Task: {rec.recommendation_type.name}")
            st.warning(f"Assigned to: Maintenance Team Lead")
    else:
        st.info("ℹ️ Automation triggers only for Priority 4+ recommendations")


def display_portfolio_view(pipeline, models):
    """Display portfolio-level view."""
    st.header("📊 Portfolio Overview")
    
    # Get all assets
    summary = pipeline.get_all_assets_summary()
    
    # Generate recommendations for all
    recommendations = []
    cost_analyses = []
    
    for _, row in summary.iterrows():
        state = models['classifier'].classify_state(row['health_score'])
        failure_prob = models['recommendation_engine'].estimate_failure_probability(
            row['rul'], row['health_score']
        )
        
        rec = models['recommendation_engine'].generate_recommendation(
            row['asset_id'], state, row['health_score'], failure_prob, row['rul']
        )
        recommendations.append(rec)
        
        cost = models['cost_factory'].estimate_cost(row['asset_id'], rec.recommendation_type)
        cost_analyses.append(cost)
    
    #  Portfolio summary
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Assets", len(recommendations))
    
    with col2:
        critical = sum(1 for r in recommendations if r.priority_level >= 4)
        st.metric("Critical Assets", critical)
    
    with col3:
        total_cost = sum(c.planned_cost for c in cost_analyses)
        st.metric("Total Investment", f"EUR {total_cost:,.0f}")
    
    with col4:
        total_savings = sum(c.potential_savings for c in cost_analyses)
        st.metric("Total Savings", f"EUR {total_savings:,.0f}")
    
    # Asset table
    st.subheader("Asset Status Table")
    
    asset_data = []
    for rec, cost in zip(recommendations, cost_analyses):
        asset_data.append({
            'Asset ID': rec.asset_id,
            'Priority': rec.priority_level,
            'Recommendation': rec.recommendation_type.name,
            'Failure Risk': f"{rec.failure_probability_pct:.1f}%",
            'RUL (cycles)': f"{rec.rul_cycles:.1f}",
            'Planned Cost': f"EUR {cost.planned_cost:,.0f}",
            'Savings': f"EUR {cost.potential_savings:,.0f}"
        })
    
    df_assets = pd.DataFrame(asset_data)
    st.dataframe(df_assets, use_container_width=True)
    
    # Recommendation distribution
    col1, col2 = st.columns(2)
    
    with col1:
        rec_types = {}
        for rec in recommendations:
            rec_type = rec.recommendation_type.name
            rec_types[rec_type] = rec_types.get(rec_type, 0) + 1
        
        fig = go.Figure(data=[
            go.Pie(labels=list(rec_types.keys()), values=list(rec_types.values()))
        ])
        fig.update_layout(title="Recommendations by Type", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Priority distribution
        priorities = {}
        for rec in recommendations:
            priorities[f"Priority {rec.priority_level}"] = priorities.get(f"Priority {rec.priority_level}", 0) + 1
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(priorities.keys()),
                y=list(priorities.values()),
                marker_color=['#dc3545', '#fd7e14', '#ffc107', '#17a2b8', '#28a745'][:len(priorities)]
            )
        ])
        fig.update_layout(title="Assets by Priority Level", height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main dashboard application."""
    st.title("🔧 Predictive Maintenance Decision Intelligence")
    st.markdown("**BridgeOps Intelligence Layer** | Asset Health Modeling & Maintenance Recommendations")
    st.divider()
    
    # Load data and models
    pipeline = load_data()
    models = initialize_models()
    
    # Sidebar
    st.sidebar.title("Navigation")
    view = st.sidebar.radio("Select View", ["Single Asset", "Portfolio", "About"])
    
    if view == "Single Asset":
        st.sidebar.divider()
        
        # Asset selector
        assets = sorted(pipeline.degradation_data['asset_id'].unique())
        selected_asset = st.sidebar.selectbox("Select Asset", assets)
        
        # Get asset data
        asset_data = pipeline.get_asset_features_with_health_score(selected_asset)
        state = models['classifier'].classify_state(asset_data['health_score'])
        
        # Main content
        display_asset_overview(asset_data, state, asset_data['health_score'])
        
        st.divider()
        
        display_features(asset_data)
        
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            display_prediction_panel(models, asset_data, state)
        
        with col2:
            rec, cost = display_recommendation_panel(
                models, asset_data, state, asset_data['health_score']
            )
        
        st.divider()
        
        display_automation_preview(rec)
    
    elif view == "Portfolio":
        display_portfolio_view(pipeline, models)
    
    else:  # About
        st.subheader("About This System")
        
        st.info(
            """
            **Predictive Maintenance Decision Intelligence** is a BridgeOps Intelligence Layer
            that transforms operational data into explainable maintenance recommendations.
            
            ### Key Features
            • **Health State Modeling** - Markov chain-based asset degradation tracking
            • **Decision Intelligence** - Rule-based recommendations (not just predictions)
            • **Economic Impact** - Business value quantification (ROI, savings, payback)
            • **Explainability** - Every recommendation includes rationale and cost analysis
            
            ### Recommendation Types
            • **Monitor Normally** - Asset operating within normal parameters
            • **Schedule Inspection** - Moderate degradation detected
            • **Schedule Maintenance** - High maintenance risk
            • **Immediate Review Required** - Critical failure risk
            
            ### Demo Data
            - 5 sample rotating equipment assets
            - Synthetic degradation data (500 cycles per asset)
            - Operating context from demo CSVs
            """
        )
        
        st.subheader("Dashboard Panels")
        st.write("""
        1. **Asset Overview** - Health state, score, RUL, operating conditions
        2. **Prediction Panel** - Failure probability, RUL, state transitions
        3. **Recommendation Panel** - Action, priority, rationale, cost impact
        4. **Automation Preview** - Workflow trigger simulation
        """)
        
        st.subheader("Technology Stack")
        st.write("""
        - **Frontend**: Streamlit
        - **ML**: Markov Chains, scikit-learn
        - **Data**: pandas, numpy
        - **Visualization**: Plotly
        - **Deployment**: Docker-ready
        """)


if __name__ == '__main__':
    main()
