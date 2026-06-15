#!/usr/bin/env python
"""
Phase 3 Demo - Decision Intelligence Layer

Demonstrates:
- Generating maintenance recommendations
- Rule-based decision logic
- Failure probability estimation
- Asset prioritization by urgency
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_pipeline import DataPipeline
from src.health_state_model import HealthStateClassifier
from src.recommendation_engine import RecommendationEngine, RecommendationPrioritizer
from src.rul_prediction import RULPredictor


def main():
    print("=" * 80)
    print("PHASE 3 DEMO: DECISION INTELLIGENCE LAYER")
    print("=" * 80)
    print()
    
    # Initialize components
    pipeline = DataPipeline()
    classifier = HealthStateClassifier()
    engine = RecommendationEngine()
    prioritizer = RecommendationPrioritizer()
    predictor = RULPredictor()
    
    # Load data
    print("📊 Loading degradation dataset...")
    try:
        df = pipeline.load_degradation_data()
        print(f"   ✓ Loaded {len(df)} records\n")
    except FileNotFoundError as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Generate recommendations for all assets
    print("🔧 Generating Maintenance Recommendations")
    print("-" * 80)
    
    recommendations = []
    assets = df['asset_id'].unique()
    
    for asset_id in sorted(assets):
        # Get latest asset state
        features = pipeline.get_asset_features_with_health_score(asset_id)
        
        # Classify health state
        state = classifier.classify_state(features['health_score'])
        
        # Estimate failure probability
        failure_prob = engine.estimate_failure_probability(
            features['rul'], features['health_score'], window_days=30
        )
        
        # Generate recommendation
        rec = engine.generate_recommendation(
            asset_id=asset_id,
            current_state=state,
            health_score=features['health_score'],
            failure_probability=failure_prob,
            rul_cycles=features['rul']
        )
        
        recommendations.append(rec)
    
    # Prioritize
    ranked = prioritizer.rank_assets(recommendations)
    
    # Display recommendations
    for idx, rec in enumerate(ranked, 1):
        priority_str = '⭐' * rec.priority_level
        
        print(f"{idx}. {rec.asset_id}")
        print(f"   {priority_str} Priority: {rec.priority_level}/5")
        print(f"   Recommendation: {rec.recommendation_type.name}")
        print(f"   Failure Probability (30d): {rec.failure_probability_pct:.1f}%")
        print(f"   RUL: {rec.rul_cycles:.1f} cycles")
        print(f"   Action: {rec.suggested_action[:60]}...")
        print(f"   Est. Cost Impact: EUR {rec.estimated_cost_impact_eur:,}")
        print()
    
    # Summary
    print("📋 Maintenance Summary")
    print("-" * 80)
    
    summary = prioritizer.get_maintenance_summary(recommendations)
    
    print(f"Total Assets Analyzed:        {summary['total_assets']}")
    print()
    print("Recommendation Distribution:")
    for rec_type, count in summary['by_recommendation_type'].items():
        print(f"  {rec_type:30s}: {count:2d} assets")
    print()
    print("Priority Distribution:")
    for priority, count in sorted(summary['by_priority'].items(), reverse=True):
        if count > 0:
            print(f"  Priority {priority}: {count:2d} assets")
    print()
    print(f"Total Estimated Cost Impact:  EUR {summary['total_estimated_cost']:,}")
    print(f"Total Downtime Risk:          {summary['total_downtime_risk']:.1f} hours")
    print()
    
    # Critical assets
    critical = prioritizer.get_critical_assets(recommendations, priority_threshold=4)
    
    print("🚨 Critical Assets Requiring Immediate Attention")
    print("-" * 80)
    
    if critical:
        for rec in critical:
            print(f"  • {rec.asset_id}: {rec.recommendation_type.name}")
            print(f"    {rec.reason}")
    else:
        print("  No critical assets at this time.")
    
    print()
    print("✅ Phase 3 Demo Complete!")
    print()
    print("Key Takeaways:")
    print("  • Recommendations are explainable (rule-based, not black-box)")
    print("  • Each asset has a clear action item (Monitor/Inspect/Maintain/Review)")
    print("  • Priority drives operational urgency")
    print("  • Cost impact enables business prioritization")
    print()


if __name__ == '__main__':
    main()
