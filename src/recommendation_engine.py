"""
Recommendation Engine - Phase 3 Deliverable

Convert model outputs into actionable maintenance recommendations.

Recommendation taxonomy:
  - Monitor Normally (low risk)
  - Schedule Inspection (moderate risk)
  - Schedule Maintenance (high risk)
  - Immediate Review Required (critical risk)
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, List
from datetime import datetime, timedelta

from src.health_state_model import HealthState


class RecommendationType(Enum):
    """Maintenance recommendation types."""
    MONITOR_NORMALLY = 1
    SCHEDULE_INSPECTION = 2
    SCHEDULE_MAINTENANCE = 3
    IMMEDIATE_REVIEW_REQUIRED = 4


@dataclass
class Recommendation:
    """Maintenance recommendation for an asset."""
    asset_id: str
    recommendation_type: RecommendationType
    priority_level: int  # 1 (low) to 5 (critical)
    failure_probability_pct: float  # Probability of failure in next 30 days
    rul_cycles: float
    reason: str  # Explainability: why this recommendation
    estimated_downtime_risk_hours: float
    estimated_cost_impact_eur: float
    suggested_action: str
    rule_trace: Dict  # Which rules fired and how
    suggested_completion_date: str


class RecommendationEngine:
    """
    Rule-based recommendation engine.
    
    Converts health states, probabilities, and RUL into explainable recommendations.
    """
    
    # Rule thresholds (configurable)
    THRESHOLDS = {
        'failure_probability_high': 0.70,  # 70%
        'failure_probability_moderate': 0.30,  # 30%
        'failure_probability_low': 0.10,  # 10%
        'rul_critical': 50,  # cycles
        'rul_high_risk': 100,
        'rul_moderate': 200,
    }
    
    def __init__(self):
        """Initialize recommendation engine."""
        self.last_recommendations = {}
        
    def generate_recommendation(self, asset_id: str, current_state: HealthState,
                              health_score: float, failure_probability: float,
                              rul_cycles: float) -> Recommendation:
        """
        Generate maintenance recommendation based on asset state.
        
        Args:
            asset_id: Asset identifier
            current_state: HealthState from Phase 2
            health_score: Health score (0-100)
            failure_probability: Probability of failure (next 30 days, 0-1)
            rul_cycles: Remaining useful life in cycles
        
        Returns:
            Recommendation with type, priority, and rationale
        """
        rule_trace = {}
        
        # Rule 1: Check failure probability
        failure_prob_pct = failure_probability * 100
        rule_trace['failure_probability_check'] = {
            'value': failure_prob_pct,
            'threshold': self.THRESHOLDS['failure_probability_high'] * 100
        }
        
        # Rule 2: Check RUL
        rule_trace['rul_check'] = {
            'value': rul_cycles,
            'thresholds': {
                'critical': self.THRESHOLDS['rul_critical'],
                'high_risk': self.THRESHOLDS['rul_high_risk'],
                'moderate': self.THRESHOLDS['rul_moderate']
            }
        }
        
        # Rule 3: Check health state
        rule_trace['health_state_check'] = {
            'value': current_state.name,
        }
        
        # Decision logic
        # Priority rule: highest risk factors win
        
        # IMMEDIATE REVIEW REQUIRED
        if (failure_prob_pct > self.THRESHOLDS['failure_probability_high'] * 100 or
            rul_cycles < self.THRESHOLDS['rul_critical'] or
            current_state == HealthState.FAILURE):
            
            rule_trace['decision'] = 'IMMEDIATE_REVIEW_REQUIRED'
            
            return Recommendation(
                asset_id=asset_id,
                recommendation_type=RecommendationType.IMMEDIATE_REVIEW_REQUIRED,
                priority_level=5,
                failure_probability_pct=failure_prob_pct,
                rul_cycles=rul_cycles,
                reason=self._build_reason(
                    'Critical failure risk detected',
                    [
                        f"failure probability {failure_prob_pct:.1f}%" if failure_prob_pct > 70 else None,
                        f"RUL {rul_cycles:.0f} cycles" if rul_cycles < 50 else None,
                        f"state is {current_state.name}" if current_state == HealthState.FAILURE else None
                    ]
                ),
                estimated_downtime_risk_hours=8.0,
                estimated_cost_impact_eur=25000,
                suggested_action='Immediate maintenance review required. Stop further operations pending assessment.',
                rule_trace=rule_trace,
                suggested_completion_date=(
                    datetime.now() + timedelta(hours=4)
                ).isoformat()
            )
        
        # SCHEDULE MAINTENANCE
        if (failure_prob_pct > self.THRESHOLDS['failure_probability_moderate'] * 100 or
            rul_cycles < self.THRESHOLDS['rul_high_risk'] or
            current_state == HealthState.CRITICAL):
            
            rule_trace['decision'] = 'SCHEDULE_MAINTENANCE'
            
            return Recommendation(
                asset_id=asset_id,
                recommendation_type=RecommendationType.SCHEDULE_MAINTENANCE,
                priority_level=4,
                failure_probability_pct=failure_prob_pct,
                rul_cycles=rul_cycles,
                reason=self._build_reason(
                    'High maintenance risk detected',
                    [
                        f"failure probability {failure_prob_pct:.1f}%" if failure_prob_pct > 30 else None,
                        f"RUL {rul_cycles:.0f} cycles" if rul_cycles < 100 else None,
                        f"state is {current_state.name}" if current_state == HealthState.CRITICAL else None
                    ]
                ),
                estimated_downtime_risk_hours=4.0,
                estimated_cost_impact_eur=8000,
                suggested_action='Schedule maintenance within next week. Plan for 4-6 hour downtime.',
                rule_trace=rule_trace,
                suggested_completion_date=(
                    datetime.now() + timedelta(days=7)
                ).isoformat()
            )
        
        # SCHEDULE INSPECTION
        if (failure_prob_pct > self.THRESHOLDS['failure_probability_low'] * 100 or
            rul_cycles < self.THRESHOLDS['rul_moderate'] or
            current_state == HealthState.DEGRADED):
            
            rule_trace['decision'] = 'SCHEDULE_INSPECTION'
            
            return Recommendation(
                asset_id=asset_id,
                recommendation_type=RecommendationType.SCHEDULE_INSPECTION,
                priority_level=2,
                failure_probability_pct=failure_prob_pct,
                rul_cycles=rul_cycles,
                reason=self._build_reason(
                    'Moderate degradation detected',
                    [
                        f"failure probability {failure_prob_pct:.1f}%" if failure_prob_pct > 10 else None,
                        f"RUL {rul_cycles:.0f} cycles" if rul_cycles < 200 else None,
                        f"state is {current_state.name}" if current_state == HealthState.DEGRADED else None
                    ]
                ),
                estimated_downtime_risk_hours=1.0,
                estimated_cost_impact_eur=1000,
                suggested_action='Schedule inspection within next 2 weeks to assess degradation trends.',
                rule_trace=rule_trace,
                suggested_completion_date=(
                    datetime.now() + timedelta(days=14)
                ).isoformat()
            )
        
        # MONITOR NORMALLY (default)
        rule_trace['decision'] = 'MONITOR_NORMALLY'
        
        return Recommendation(
            asset_id=asset_id,
            recommendation_type=RecommendationType.MONITOR_NORMALLY,
            priority_level=1,
            failure_probability_pct=failure_prob_pct,
            rul_cycles=rul_cycles,
            reason='Asset operating within normal parameters. Continue standard monitoring.',
            estimated_downtime_risk_hours=0.0,
            estimated_cost_impact_eur=0,
            suggested_action='Continue normal operations with routine monitoring.',
            rule_trace=rule_trace,
            suggested_completion_date='N/A'
        )
    
    @staticmethod
    def _build_reason(base_reason: str, factors: List) -> str:
        """
        Build explainable reason from factors.
        
        Args:
            base_reason: Primary reason
            factors: List of contributing factors (None values filtered out)
        
        Returns:
            Full reason string
        """
        active_factors = [f for f in factors if f is not None]
        if active_factors:
            return f"{base_reason}: {', '.join(active_factors)}."
        return base_reason + "."
    
    def estimate_failure_probability(self, rul_cycles: float, 
                                    health_score: float,
                                    window_days: int = 30) -> float:
        """
        Estimate failure probability within a time window.
        
        Simple baseline: use RUL to estimate probability
        
        Args:
            rul_cycles: Remaining useful life in cycles
            health_score: Current health score (0-100)
            window_days: Time window (default 30 days)
        
        Returns:
            Estimated failure probability (0-1)
        """
        # Simple model: assume ~10 cycles per day of operation
        cycles_in_window = window_days * 10
        
        if rul_cycles <= 0:
            return 1.0
        
        # Probability = cycles_in_window / rul_cycles (capped at 1.0)
        # This gives higher probability if RUL is short relative to window
        probability = min(cycles_in_window / rul_cycles, 1.0)
        
        # Adjust by health score (lower health score = higher probability)
        health_factor = (100 - health_score) / 100
        adjusted_probability = probability * (0.5 + health_factor * 0.5)
        
        return min(adjusted_probability, 1.0)


class RecommendationPrioritizer:
    """Prioritize assets based on recommendations."""
    
    @staticmethod
    def rank_assets(recommendations: List[Recommendation]) -> List[Recommendation]:
        """
        Rank assets by urgency.
        
        Sort by:
        1. Priority level (descending)
        2. Failure probability (descending)
        
        Args:
            recommendations: List of Recommendation objects
        
        Returns:
            Sorted list of recommendations
        """
        return sorted(
            recommendations,
            key=lambda r: (
                -r.priority_level,  # Negative for descending
                -r.failure_probability_pct
            )
        )
    
    @staticmethod
    def get_critical_assets(recommendations: List[Recommendation],
                           priority_threshold: int = 4) -> List[Recommendation]:
        """
        Filter critical assets needing immediate attention.
        
        Args:
            recommendations: List of recommendations
            priority_threshold: Minimum priority level for critical
        
        Returns:
            List of critical recommendations
        """
        return [r for r in recommendations if r.priority_level >= priority_threshold]
    
    @staticmethod
    def get_maintenance_summary(recommendations: List[Recommendation]) -> Dict:
        """
        Generate summary statistics across all recommendations.
        
        Args:
            recommendations: List of recommendations
        
        Returns:
            Summary dict with counts by type
        """
        summary = {
            'total_assets': len(recommendations),
            'by_recommendation_type': {},
            'by_priority': {},
            'total_estimated_cost': 0,
            'total_downtime_risk': 0
        }
        
        for rec_type in RecommendationType:
            summary['by_recommendation_type'][rec_type.name] = 0
        
        for priority in range(1, 6):
            summary['by_priority'][priority] = 0
        
        for rec in recommendations:
            summary['by_recommendation_type'][rec.recommendation_type.name] += 1
            summary['by_priority'][rec.priority_level] += 1
            summary['total_estimated_cost'] += rec.estimated_cost_impact_eur
            summary['total_downtime_risk'] += rec.estimated_downtime_risk_hours
        
        return summary
