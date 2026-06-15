"""
Cost Model - Phase 4 Deliverable

Connect technical recommendations to business value.

Example cost model (from spec):
- Reactive Repair Cost: EUR 25,000
- Planned Maintenance Cost: EUR 8,000
- Potential Savings: EUR 17,000 per action
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.recommendation_engine import RecommendationType


@dataclass
class CostAnalysis:
    """Cost analysis for a maintenance action."""
    asset_id: str
    recommendation_type: RecommendationType
    reactive_cost: float  # Cost if failure occurs
    planned_cost: float   # Cost if maintenance is planned
    potential_savings: float  # Difference
    downtime_hours: float
    production_value_per_hour: float
    revenue_impact: float


class CostFactory:
    """Generate cost estimates for recommendations."""
    
    # Default cost model (EUR)
    DEFAULT_COSTS = {
        RecommendationType.MONITOR_NORMALLY: {
            'reactive': 0,
            'planned': 0,
            'downtime_hours': 0
        },
        RecommendationType.SCHEDULE_INSPECTION: {
            'reactive': 20000,  # If not caught, escalates
            'planned': 1000,    # Quick inspection
            'downtime_hours': 1
        },
        RecommendationType.SCHEDULE_MAINTENANCE: {
            'reactive': 35000,  # Unplanned: downtime + emergency parts + labor
            'planned': 8000,    # Planned: standard parts + scheduled labor
            'downtime_hours': 6
        },
        RecommendationType.IMMEDIATE_REVIEW_REQUIRED: {
            'reactive': 50000,  # Catastrophic failure: max damage
            'planned': 25000,   # Emergency maintenance: high cost but controlled
            'downtime_hours': 24
        }
    }
    
    def __init__(self, cost_model: Dict = None):
        """
        Initialize cost factory.
        
        Args:
            cost_model: Custom cost model (defaults to DEFAULT_COSTS if None)
        """
        self.cost_model = cost_model or self.DEFAULT_COSTS.copy()
    
    def estimate_cost(self, asset_id: str, recommendation_type: RecommendationType,
                     production_value_per_hour: float = 5000) -> CostAnalysis:
        """
        Estimate costs for a recommendation.
        
        Args:
            asset_id: Asset identifier
            recommendation_type: Type of recommendation
            production_value_per_hour: Revenue per production hour (EUR)
        
        Returns:
            CostAnalysis object
        """
        if recommendation_type not in self.cost_model:
            raise ValueError(f"Unknown recommendation type: {recommendation_type}")
        
        costs = self.cost_model[recommendation_type]
        
        reactive_cost = costs['reactive']
        planned_cost = costs['planned']
        downtime_hours = costs['downtime_hours']
        
        # Calculate revenue impact from downtime
        revenue_impact = downtime_hours * production_value_per_hour
        
        # Potential savings = (reactive cost + revenue loss) - planned cost
        total_reactive_impact = reactive_cost + revenue_impact
        potential_savings = total_reactive_impact - planned_cost
        
        return CostAnalysis(
            asset_id=asset_id,
            recommendation_type=recommendation_type,
            reactive_cost=reactive_cost,
            planned_cost=planned_cost,
            potential_savings=potential_savings,
            downtime_hours=downtime_hours,
            production_value_per_hour=production_value_per_hour,
            revenue_impact=revenue_impact
        )
    
    def update_cost(self, recommendation_type: RecommendationType,
                   reactive: float = None, planned: float = None,
                   downtime_hours: float = None):
        """
        Update cost estimates for a recommendation type.
        
        Args:
            recommendation_type: Type to update
            reactive: New reactive cost
            planned: New planned cost
            downtime_hours: New downtime hours
        """
        if recommendation_type not in self.cost_model:
            self.cost_model[recommendation_type] = {
                'reactive': 0, 'planned': 0, 'downtime_hours': 0
            }
        
        if reactive is not None:
            self.cost_model[recommendation_type]['reactive'] = reactive
        if planned is not None:
            self.cost_model[recommendation_type]['planned'] = planned
        if downtime_hours is not None:
            self.cost_model[recommendation_type]['downtime_hours'] = downtime_hours


class PortfolioOptimizer:
    """Optimize maintenance portfolio by ROI."""
    
    def __init__(self, cost_factory: CostFactory = None):
        """
        Initialize optimizer.
        
        Args:
            cost_factory: CostFactory instance
        """
        self.cost_factory = cost_factory or CostFactory()
    
    def rank_assets_by_roi(self, cost_analyses: List[CostAnalysis],
                          budget: float = None) -> List[Dict]:
        """
        Rank assets by Return on Investment (ROI).
        
        ROI = potential_savings / planned_cost (%)
        
        Args:
            cost_analyses: List of CostAnalysis objects
            budget: Available budget (optional, for feasibility check)
        
        Returns:
            Ranked list of dicts with asset, ROI, and other metrics
        """
        ranked = []
        
        for analysis in cost_analyses:
            if analysis.planned_cost > 0:
                roi_pct = (analysis.potential_savings / analysis.planned_cost) * 100
            else:
                roi_pct = 0 if analysis.potential_savings == 0 else float('inf')
            
            ranked.append({
                'asset_id': analysis.asset_id,
                'recommendation_type': analysis.recommendation_type.name,
                'planned_cost': analysis.planned_cost,
                'reactive_cost': analysis.reactive_cost,
                'potential_savings': analysis.potential_savings,
                'roi_pct': roi_pct,
                'downtime_hours': analysis.downtime_hours,
                'revenue_impact': analysis.revenue_impact,
                'urgency_metric': analysis.potential_savings / max(analysis.planned_cost, 1)
            })
        
        # Sort by ROI (descending)
        ranked.sort(key=lambda x: x['roi_pct'], reverse=True)
        
        # Add feasibility if budget provided
        if budget is not None:
            cumulative = 0
            for item in ranked:
                cumulative += item['planned_cost']
                item['feasible'] = cumulative <= budget
        
        return ranked
    
    def identify_quick_wins(self, cost_analyses: List[CostAnalysis],
                           roi_threshold: float = 1.0,
                           cost_threshold: float = 15000) -> List[Dict]:
        """
        Identify quick-win maintenance actions.
        
        Quick wins = high ROI + low cost
        
        Args:
            cost_analyses: List of CostAnalysis objects
            roi_threshold: Minimum ROI multiplier (default 1.0 = break-even)
            cost_threshold: Maximum cost for quick-win (EUR)
        
        Returns:
            List of quick-win opportunities
        """
        ranked = self.rank_assets_by_roi(cost_analyses)
        
        quick_wins = []
        for item in ranked:
            if (item['planned_cost'] <= cost_threshold and
                item['roi_pct'] >= roi_threshold * 100):
                quick_wins.append(item)
        
        return quick_wins
    
    def calculate_portfolio_impact(self, cost_analyses: List[CostAnalysis],
                                  implementation_rate: float = 1.0) -> Dict:
        """
        Calculate total portfolio impact.
        
        Args:
            cost_analyses: List of CostAnalysis objects
            implementation_rate: Fraction of recommendations implemented (0-1)
        
        Returns:
            Portfolio summary dict
        """
        total_reactive_cost = sum(ca.reactive_cost for ca in cost_analyses)
        total_planned_cost = sum(ca.planned_cost for ca in cost_analyses)
        total_revenue_impact = sum(ca.revenue_impact for ca in cost_analyses)
        total_potential_savings = sum(ca.potential_savings for ca in cost_analyses)
        total_downtime = sum(ca.downtime_hours for ca in cost_analyses)
        
        # Apply implementation rate
        implemented_planned_cost = total_planned_cost * implementation_rate
        implemented_savings = total_potential_savings * implementation_rate
        
        # Calculate metrics
        total_investment = total_planned_cost
        net_benefit = implemented_savings - implemented_planned_cost
        roi_pct = (net_benefit / max(total_investment, 1)) * 100 if total_investment > 0 else 0
        payback_months = (total_planned_cost / max(implemented_savings, 1)) * 12 if implemented_savings > 0 else float('inf')
        
        return {
            'total_assets': len(cost_analyses),
            'total_reactive_if_no_action': total_reactive_cost,
            'total_planned_cost': total_planned_cost,
            'total_revenue_impact_downtime': total_revenue_impact,
            'total_potential_savings': total_potential_savings,
            'total_downtime_hours': total_downtime,
            'implementation_rate': implementation_rate,
            'implemented_planned_cost': implemented_planned_cost,
            'implemented_savings': implemented_savings,
            'net_benefit': net_benefit,
            'roi_percentage': roi_pct,
            'payback_months': payback_months,
            'cost_per_asset': total_planned_cost / max(len(cost_analyses), 1)
        }
    
    def identify_budget_optimal_set(self, cost_analyses: List[CostAnalysis],
                                   budget: float) -> Dict:
        """
        Find optimal set of maintenance actions within budget (greedy algorithm).
        
        Args:
            cost_analyses: List of CostAnalysis objects
            budget: Available budget (EUR)
        
        Returns:
            Dict with selected actions and remaining budget
        """
        ranked = self.rank_assets_by_roi(cost_analyses)
        
        selected = []
        remaining_budget = budget
        
        for item in ranked:
            if item['planned_cost'] <= remaining_budget:
                selected.append(item)
                remaining_budget -= item['planned_cost']
        
        total_savings = sum(item['potential_savings'] for item in selected)
        total_cost = sum(item['planned_cost'] for item in selected)
        
        return {
            'selected_assets': selected,
            'total_cost': total_cost,
            'total_savings': total_savings,
            'remaining_budget': remaining_budget,
            'count': len(selected),
            'roi_percentage': (total_savings / total_cost * 100) if total_cost > 0 else 0
        }
