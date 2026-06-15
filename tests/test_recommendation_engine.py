"""
Tests for Phase 3 - Decision Intelligence Layer.

Validates:
- Recommendation generation
- Rule logic
- Failure probability estimation
- Prioritization
"""

import pytest
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.health_state_model import HealthState
from src.recommendation_engine import (
    RecommendationEngine, RecommendationType, RecommendationPrioritizer
)
from src.rul_prediction import RULPredictor, FailureProbabilityCalculator


class TestRecommendationEngine:
    """Test recommendation generation."""
    
    def setup_method(self):
        """Initialize engine for each test."""
        self.engine = RecommendationEngine()
    
    def test_immediate_review_high_probability(self):
        """Test IMMEDIATE_REVIEW when failure probability is very high."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.HEALTHY,
            health_score=15,
            failure_probability=0.85,
            rul_cycles=30
        )
        
        assert rec.recommendation_type == RecommendationType.IMMEDIATE_REVIEW_REQUIRED
        assert rec.priority_level == 5
    
    def test_immediate_review_low_rul(self):
        """Test IMMEDIATE_REVIEW when RUL is critical."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.DEGRADED,
            health_score=40,
            failure_probability=0.3,
            rul_cycles=20
        )
        
        assert rec.recommendation_type == RecommendationType.IMMEDIATE_REVIEW_REQUIRED
        assert rec.priority_level == 5
    
    def test_schedule_maintenance(self):
        """Test SCHEDULE_MAINTENANCE recommendation."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.DEGRADED,
            health_score=55,
            failure_probability=0.40,
            rul_cycles=150
        )
        
        assert rec.recommendation_type == RecommendationType.SCHEDULE_MAINTENANCE
        assert rec.priority_level == 4
    
    def test_schedule_inspection(self):
        """Test SCHEDULE_INSPECTION recommendation."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.DEGRADED,
            health_score=70,
            failure_probability=0.15,
            rul_cycles=250
        )
        
        assert rec.recommendation_type == RecommendationType.SCHEDULE_INSPECTION
        assert rec.priority_level == 2
    
    def test_monitor_normally(self):
        """Test MONITOR_NORMALLY recommendation."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.HEALTHY,
            health_score=85,
            failure_probability=0.05,
            rul_cycles=450
        )
        
        assert rec.recommendation_type == RecommendationType.MONITOR_NORMALLY
        assert rec.priority_level == 1
    
    def test_recommendation_has_rationale(self):
        """Test that recommendation includes explanation."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.DEGRADED,
            health_score=60,
            failure_probability=0.25,
            rul_cycles=150
        )
        
        assert len(rec.reason) > 0
        assert 'Asset' in rec.reason or 'asset' in rec.reason or len(rec.reason) > 10
    
    def test_cost_impact_assigned(self):
        """Test that cost impact is assigned to recommendation."""
        rec = self.engine.generate_recommendation(
            asset_id='Test Asset',
            current_state=HealthState.CRITICAL,
            health_score=40,
            failure_probability=0.75,
            rul_cycles=40
        )
        
        assert rec.estimated_cost_impact_eur > 0


class TestFailureProbabilityEstimation:
    """Test failure probability calculations."""
    
    def test_rul_to_probability_conversion(self):
        """Test RUL estimates are converted to probabilities."""
        predictor = RULPredictor()
        
        # Low RUL = high failure probability
        prob_low_rul = predictor.estimate_failure_probability_window(
            rul_cycles=50, window_days=30
        )
        
        # High RUL = low failure probability
        prob_high_rul = predictor.estimate_failure_probability_window(
            rul_cycles=500, window_days=30
        )
        
        assert prob_low_rul > prob_high_rul
    
    def test_exponential_failure_model(self):
        """Test exponential failure model."""
        calc = FailureProbabilityCalculator()
        
        # At zero RUL, probability should be 1.0
        prob = calc.exponential_model(rul=0.1, window_cycles=100)
        assert prob >= 0.9
        
        # At high RUL relative to window, probability should be low
        prob = calc.exponential_model(rul=1000, window_cycles=10)
        assert prob < 0.1
    
    def test_failure_probability_bounded(self):
        """Test failure probability is bounded [0, 1]."""
        calc = FailureProbabilityCalculator()
        
        prob = calc.exponential_model(rul=100, window_cycles=10)
        assert 0 <= prob <= 1
        
        prob = calc.linear_model(rul=100, window_cycles=200)
        assert 0 <= prob <= 1
        
        prob = calc.weibull_model(rul=100, window_cycles=200)
        assert 0 <= prob <= 1


class TestRecommendationPrioritization:
    """Test prioritization logic."""
    
    def setup_method(self):
        """Create sample recommendations."""
        self.engine = RecommendationEngine()
        
        self.recommendations = [
            self.engine.generate_recommendation(
                'Asset A', HealthState.HEALTHY, 85, 0.05, 450
            ),
            self.engine.generate_recommendation(
                'Asset B', HealthState.CRITICAL, 40, 0.75, 40
            ),
            self.engine.generate_recommendation(
                'Asset C', HealthState.DEGRADED, 65, 0.20, 250
            ),
        ]
    
    def test_rank_by_priority(self):
        """Test assets are ranked by priority."""
        ranked = RecommendationPrioritizer.rank_assets(self.recommendations)
        
        # Highest priority should be first
        assert ranked[0].priority_level >= ranked[1].priority_level >= ranked[2].priority_level
    
    def test_filter_critical_assets(self):
        """Test filtering critical assets."""
        critical = RecommendationPrioritizer.get_critical_assets(
            self.recommendations, priority_threshold=4
        )
        
        assert len(critical) == 1  # Only Asset B
        assert critical[0].asset_id == 'Asset B'
    
    def test_maintenance_summary(self):
        """Test maintenance summary generation."""
        summary = RecommendationPrioritizer.get_maintenance_summary(
            self.recommendations
        )
        
        assert summary['total_assets'] == 3
        assert 'by_recommendation_type' in summary
        assert 'total_estimated_cost' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
