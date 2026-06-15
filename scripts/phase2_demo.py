#!/usr/bin/env python
"""
Phase 2 Demo - Health State Layer

Demonstrates:
- Loading and normalizing asset degradation data
- Classifying assets into health states
- Computing transition probabilities
- Explaining asset health
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_pipeline import DataPipeline
from src.health_state_model import HealthStateClassifier


def main():
    print("=" * 80)
    print("PHASE 2 DEMO: HEALTH STATE LAYER")
    print("=" * 80)
    print()
    
    # Initialize pipeline
    pipeline = DataPipeline()
    classifier = HealthStateClassifier()
    
    # Load data
    print("📊 Loading degradation dataset...")
    try:
        df = pipeline.load_degradation_data()
        print(f"   Loaded {len(df)} records for {df['asset_id'].nunique()} assets\n")
    except FileNotFoundError as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Get asset summary
    print("📋 Asset Summary with Health Scores")
    print("-" * 80)
    summary = pipeline.get_all_assets_summary()
    
    for idx, row in summary.iterrows():
        asset_id = row['asset_id']
        health_score = row['health_score']
        rul = row['rul']
        
        # Determine health state
        state = classifier.classify_state(health_score)
        
        # Color coding emoji
        if state.name == 'HEALTHY':
            emoji = '🟢'
        elif state.name == 'DEGRADED':
            emoji = '🟡'
        elif state.name == 'CRITICAL':
            emoji = '🔴'
        else:  # FAILURE
            emoji = '⚫'
        
        print(f"{emoji} {asset_id:30s} | Health: {health_score:5.1f}/100 | RUL: {rul:6.1f} cycles | State: {state.name}")
    
    print()
    
    # Detailed analysis for first asset
    print("🔍 Detailed Analysis: Conveyor Drive A")
    print("-" * 80)
    
    asset_features = pipeline.get_asset_features_with_health_score('Conveyor Drive A')
    
    assessment = classifier.classify_asset(
        asset_id=asset_features['asset_id'],
        health_score=asset_features['health_score'],
        vibration_norm=(asset_features['vibration'] / 5.0),  # Simple normalization
        temperature_norm=(asset_features['temperature'] - 50) / 50.0,
        pressure_norm=(asset_features['pressure'] - 80) / 80.0,
        rul_norm=min(asset_features['rul'] / 500.0, 1.0),
        current_cycle=int(asset_features['cycle']),
        rul_cycles=asset_features['rul']
    )
    
    explanation = classifier.get_state_explanation(assessment)
    
    print(f"Asset ID:              {explanation['asset_id']}")
    print(f"Current State:         {explanation['current_state']}")
    print(f"Health Score:          {explanation['health_score']}/100")
    print(f"RUL Remaining:         {explanation['rul_cycles_remaining']} cycles")
    print(f"Top Risk Driver:       {explanation['top_risk_driver']}")
    print()
    
    print("📊 Transition Probabilities (Next Step):")
    for state_name, prob in explanation['transition_probabilities'].items():
        prob_pct = prob * 100
        bar = '█' * int(prob_pct / 5)
        print(f"  → {state_name:12s}: {prob:.3f} ({prob_pct:5.1f}%) {bar}")
    
    print()
    print("📈 10-Step State Forecast:")
    for i, state in enumerate(explanation['forecast_10_step'], 1):
        print(f"  Step {i:2d}: {state}")
    
    print()
    
    # Transition Matrix
    print("🔄 Markov Transition Matrix (Reference)")
    print("-" * 80)
    print("                → HEALTHY  DEGRADED  CRITICAL  FAILURE")
    
    states = ['HEALTHY', 'DEGRADED', 'CRITICAL', 'FAILURE']
    matrix = classifier.get_transition_matrix()
    
    for i, state in enumerate(states):
        probs = matrix[i]
        row_str = f"  From {state:8s} |"
        for prob in probs:
            row_str += f'  {prob:6.2%}'
        print(row_str)
    
    print()
    print("✅ Phase 2 Demo Complete!")
    print()
    print("Key Takeaways:")
    print("  • Health states are interpretable (HEALTHY → DEGRADED → CRITICAL → FAILURE)")
    print("  • Transition probabilities follow realistic degradation patterns")
    print("  • Top risk drivers drive explainability")
    print("  • 10-step forecast shows degradation trajectory")
    print()


if __name__ == '__main__':
    main()
