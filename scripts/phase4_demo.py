#!/usr/bin/env python
"""
Phase 4 Demo - Economic Impact Layer

Demonstrates:
- Cost estimation for recommendations
- ROI calculations
- Portfolio optimization
- Quick-win identification
- Budget allocation
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_pipeline import DataPipeline
from src.health_state_model import HealthStateClassifier
from src.recommendation_engine import RecommendationEngine
from src.cost_model import CostFactory, PortfolioOptimizer


def main():
    print("=" * 80)
    print("PHASE 4 DEMO: ECONOMIC IMPACT LAYER")
    print("=" * 80)
    print()
    
    # Initialize components
    pipeline = DataPipeline()
    classifier = HealthStateClassifier()
    engine = RecommendationEngine()
    cost_factory = CostFactory()
    optimizer = PortfolioOptimizer(cost_factory)
    
    # Load data
    print("📊 Loading degradation dataset...")
    try:
        df = pipeline.load_degradation_data()
        print(f"   ✓ Loaded for {df['asset_id'].nunique()} assets\n")
    except FileNotFoundError as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Generate recommendations and cost estimates
    print("💰 Generating Cost Estimates for Recommendations")
    print("-" * 80)
    
    cost_analyses = []
    assets = sorted(df['asset_id'].unique())
    
    for asset_id in assets:
        # Get latest state
        features = pipeline.get_asset_features_with_health_score(asset_id)
        state = classifier.classify_state(features['health_score'])
        
        # Get recommendation
        failure_prob = engine.estimate_failure_probability(
            features['rul'], features['health_score']
        )
        rec = engine.generate_recommendation(
            asset_id, state, features['health_score'], failure_prob, features['rul']
        )
        
        # Get cost analysis
        cost = cost_factory.estimate_cost(asset_id, rec.recommendation_type)
        cost_analyses.append(cost)
        
        print(f"{asset_id:30s} | {rec.recommendation_type.name:30s} | "
              f"Cost: EUR {cost.planned_cost:7,.0f} | "
              f"Savings: EUR {cost.potential_savings:7,.0f}")
    
    print()
    
    # ROI Ranking
    print("📈 Assets Ranked by ROI")
    print("-" * 80)
    
    ranked = optimizer.rank_assets_by_roi(cost_analyses)
    
    for idx, item in enumerate(ranked, 1):
        print(f"{idx}. {item['asset_id']:30s} | "
              f"ROI: {item['roi_pct']:6.1f}% | "
              f"Cost: EUR {item['planned_cost']:7,.0f} | "
              f"Savings: EUR {item['potential_savings']:7,.0f}")
    
    print()
    
    # Portfolio Summary
    print("📊 Portfolio Impact Analysis")
    print("-" * 80)
    
    impact = optimizer.calculate_portfolio_impact(cost_analyses, implementation_rate=1.0)
    
    print(f"Total Assets:                    {impact['total_assets']}")
    print(f"Total Planned Investment:        EUR {impact['total_planned_cost']:,.0f}")
    print(f"Total Potential Savings:         EUR {impact['total_potential_savings']:,.0f}")
    print(f"Net Benefit (100% implementation): EUR {impact['net_benefit']:,.0f}")
    print(f"Average ROI:                     {impact['roi_percentage']:.1f}%")
    print()
    
    if impact['payback_months'] != float('inf'):
        print(f"Payback Period:                  {impact['payback_months']:.1f} months")
    else:
        print(f"Payback Period:                  N/A (no savings)")
    
    print(f"Total Downtime Risk (planned):    {impact['total_downtime_hours']:.1f} hours")
    print()
    
    # Quick Wins
    print("⚡ Quick-Win Opportunities (High ROI, Low Cost)")
    print("-" * 80)
    
    quick_wins = optimizer.identify_quick_wins(cost_analyses, roi_threshold=0.5, cost_threshold=15000)
    
    if quick_wins:
        for item in quick_wins:
            print(f"  • {item['asset_id']:30s} | "
                  f"Cost: EUR {item['planned_cost']:6,.0f} | "
                  f"ROI: {item['roi_pct']:5.1f}%")
    else:
        print("  No quick wins identified with current thresholds.")
    
    print()
    
    # Budget Optimization
    print("💼 Budget Allocation Optimization")
    print("-" * 80)
    
    budget_scenarios = [10000, 25000, 50000, 100000]
    
    for budget in budget_scenarios:
        optimal = optimizer.identify_budget_optimal_set(cost_analyses, budget)
        
        print(f"\nBudget: EUR {budget:,}")
        print(f"  Selected Actions:    {optimal['count']} assets")
        print(f"  Total Cost:          EUR {optimal['total_cost']:,.0f}")
        print(f"  Total Savings:       EUR {optimal['total_savings']:,.0f}")
        print(f"  ROI:                 {optimal['roi_percentage']:.1f}%")
        print(f"  Remaining Budget:    EUR {optimal['remaining_budget']:,.0f}")
    
    print()
    print("✅ Phase 4 Demo Complete!")
    print()
    print("Key Takeaways:")
    print("  • Recommendations have quantified business value")
    print("  • Portfolio-level ROI enables strategic prioritization")
    print("  • Budget constraints can be optimized greedily")
    print("  • Quick wins provide fast payback")
    print()


if __name__ == '__main__':
    main()
