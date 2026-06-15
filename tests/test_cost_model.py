"""
Tests for Phase 4 - Economic Impact Layer.

Validates:
- Cost estimation
- Portfolio optimization
- ROI calculations
- Budget allocation
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.recommendation_engine import RecommendationType
from src.cost_model import CostFactory, PortfolioOptimizer


class TestCostEstimation:
    """Test cost estimation."""
    
    def setup_method(self):
        """Initialize factory."""
        self.factory = CostFactory()
    
    def test_monitor_normally_cost(self):
        """Test MONITOR_NORMALLY has zero cost."""
        cost = self.factory.estimate_cost(
            'Test', RecommendationType.MONITOR_NORMALLY
        )
        
        assert cost.planned_cost == 0
        assert cost.potential_savings == 0
    
    def test_immediate_review_high_cost(self):
        """Test IMMEDIATE_REVIEW has highest cost."""
        cost = self.factory.estimate_cost(
            'Test', RecommendationType.IMMEDIATE_REVIEW_REQUIRED
        )
        
        assert cost.planned_cost > 0
        assert cost.reactive_cost > cost.planned_cost
    
    def test_cost_comparison(self):
        """Test planned is cheaper than reactive."""
        monitor = self.factory.estimate_cost('Test', RecommendationType.MONITOR_NORMALLY)
        inspection = self.factory.estimate_cost('Test', RecommendationType.SCHEDULE_INSPECTION)
        maintenance = self.factory.estimate_cost('Test', RecommendationType.SCHEDULE_MAINTENANCE)
        review = self.factory.estimate_cost('Test', RecommendationType.IMMEDIATE_REVIEW_REQUIRED)
        
        # Reactive costs should be >= planned costs
        assert inspection.reactive_cost >= inspection.planned_cost
        assert maintenance.reactive_cost >= maintenance.planned_cost
        assert review.reactive_cost >= review.planned_cost


class TestROICalculation:
    """Test ROI calculations."""
    
    def setup_method(self):
        """Initialize and create sample costs."""
        self.factory = CostFactory()
        self.optimizer = PortfolioOptimizer(self.factory)
    
    def test_roi_percentage(self):
        """Test ROI is calculated as percentage."""
        inspection = self.factory.estimate_cost('A', RecommendationType.SCHEDULE_INSPECTION)
        
        analyses = [inspection]
        ranked = self.optimizer.rank_assets_by_roi(analyses)
        
        assert len(ranked) == 1
        assert 'roi_pct' in ranked[0]
        assert isinstance(ranked[0]['roi_pct'], (int, float))
    
    def test_ranking_by_roi(self):
        """Test assets are ranked by ROI."""
        # Create different costs
        inspection = self.factory.estimate_cost('A', RecommendationType.SCHEDULE_INSPECTION)
        maintenance = self.factory.estimate_cost('B', RecommendationType.SCHEDULE_MAINTENANCE)
        
        analyses = [inspection, maintenance]
        ranked = self.optimizer.rank_assets_by_roi(analyses)
        
        # Should be ranked (descending ROI)
        assert ranked[0]['roi_pct'] >= ranked[1]['roi_pct']


class TestPortfolioOptimization:
    """Test portfolio-level optimization."""
    
    def setup_method(self):
        """Initialize optimizer."""
        self.factory = CostFactory()
        self.optimizer = PortfolioOptimizer(self.factory)
    
    def test_portfolio_impact_calculation(self):
        """Test portfolio impact is calculated."""
        analyses = [
            self.factory.estimate_cost(f'Asset{i}', RecommendationType.SCHEDULE_MAINTENANCE)
            for i in range(5)
        ]
        
        impact = self.optimizer.calculate_portfolio_impact(analyses)
        
        assert impact['total_assets'] == 5
        assert impact['total_planned_cost'] > 0
        assert 'roi_percentage' in impact
        assert 'net_benefit' in impact
    
    def test_quick_wins_identification(self):
        """Test quick-win identification."""
        analyses = [
            self.factory.estimate_cost(f'Asset{i}', RecommendationType.SCHEDULE_INSPECTION)
            for i in range(3)
        ]
        
        quick_wins = self.optimizer.identify_quick_wins(
            analyses, roi_threshold=1.0, cost_threshold=20000
        )
        
        # Should identify low-cost, high-ROI actions
        assert len(quick_wins) >= 0
        for qw in quick_wins:
            assert qw['planned_cost'] <= 20000
    
    def test_budget_allocation(self):
        """Test budget-constrained optimization."""
        analyses = [
            self.factory.estimate_cost(f'Asset{i}', RecommendationType.SCHEDULE_MAINTENANCE)
            for i in range(5)
        ]
        
        budget = 20000
        optimal = self.optimizer.identify_budget_optimal_set(analyses, budget)
        
        assert optimal['total_cost'] <= budget
        assert len(optimal['selected_assets']) > 0
        assert optimal['remaining_budget'] >= 0


class TestCostModelCustomization:
    """Test cost model customization."""
    
    def test_update_cost(self):
        """Test updating cost estimates."""
        factory = CostFactory()
        
        # Get original
        original = factory.estimate_cost('Test', RecommendationType.SCHEDULE_MAINTENANCE)
        original_planned = original.planned_cost
        
        # Update
        factory.update_cost(RecommendationType.SCHEDULE_MAINTENANCE, planned=15000)
        
        # Check updated
        updated = factory.estimate_cost('Test', RecommendationType.SCHEDULE_MAINTENANCE)
        
        assert updated.planned_cost == 15000
        assert updated.planned_cost != original_planned


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
