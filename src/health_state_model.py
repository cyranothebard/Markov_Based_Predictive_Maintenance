"""
Health State Model - Phase 2 Deliverable

Interpretable health-state modeling with Markov transitions.

Health state taxonomy:
  - HEALTHY (health score 80-100)
  - DEGRADED (health score 60-79)
  - CRITICAL (health score 30-59)
  - FAILURE (health score < 30)
"""

import numpy as np
import pandas as pd
from enum import Enum
from typing import Dict, Tuple
from dataclasses import dataclass


class HealthState(Enum):
    """Asset health state taxonomy."""
    HEALTHY = 1
    DEGRADED = 2
    CRITICAL = 3
    FAILURE = 4


@dataclass
class HealthAssessment:
    """Result of health state classification."""
    asset_id: str
    current_state: HealthState
    health_score: float
    vibration_norm: float
    temperature_norm: float
    pressure_norm: float
    rul_norm: float
    next_state_probabilities: Dict[HealthState, float]
    current_cycle: int
    rul_cycles: float


class HealthStateClassifier:
    """
    Markov-based health state classifier.
    
    Classifies assets into health states and predicts transition probabilities.
    """
    
    # Health score thresholds for state classification
    STATE_THRESHOLDS = {
        HealthState.HEALTHY: (80, 100),
        HealthState.DEGRADED: (60, 79),
        HealthState.CRITICAL: (30, 59),
        HealthState.FAILURE: (0, 29)
    }
    
    # Markov transition matrix
    # P[i][j] = probability of transitioning from state i to state j
    # Order: HEALTHY, DEGRADED, CRITICAL, FAILURE
    TRANSITION_MATRIX = np.array([
        [0.84, 0.13, 0.02, 0.01],  # From HEALTHY
        [0.00, 0.76, 0.19, 0.05],  # From DEGRADED
        [0.00, 0.00, 0.62, 0.38],  # From CRITICAL
        [0.00, 0.00, 0.00, 1.00]   # From FAILURE (absorbing state)
    ])
    
    STATE_TO_ROW = {
        HealthState.HEALTHY: 0,
        HealthState.DEGRADED: 1,
        HealthState.CRITICAL: 2,
        HealthState.FAILURE: 3
    }
    
    def classify_state(self, health_score: float) -> HealthState:
        """
        Classify asset into health state based on health score.
        
        Args:
            health_score: Composite health score (0-100)
        
        Returns:
            HealthState enum
        """
        for state, (min_score, max_score) in self.STATE_THRESHOLDS.items():
            if min_score <= health_score <= max_score:
                return state
        
        # Fallback (should never reach here)
        return HealthState.FAILURE
    
    def get_transition_probabilities(self, current_state: HealthState) -> Dict[HealthState, float]:
        """
        Get probability distribution over next states.
        
        Args:
            current_state: Current HealthState
        
        Returns:
            Dict mapping HealthState to transition probability
        """
        row_idx = self.STATE_TO_ROW[current_state]
        transition_probs = self.TRANSITION_MATRIX[row_idx]
        
        result = {
            HealthState.HEALTHY: transition_probs[0],
            HealthState.DEGRADED: transition_probs[1],
            HealthState.CRITICAL: transition_probs[2],
            HealthState.FAILURE: transition_probs[3]
        }
        
        return result
    
    def classify_asset(self, asset_id: str, health_score: float, 
                      vibration_norm: float, temperature_norm: float, 
                      pressure_norm: float, rul_norm: float, 
                      current_cycle: int, rul_cycles: float) -> HealthAssessment:
        """
        Classify asset and compute full health assessment.
        
        Args:
            asset_id: Asset identifier
            health_score: Composite health score (0-100)
            vibration_norm: Normalized vibration (0-1)
            temperature_norm: Normalized temperature (0-1)
            pressure_norm: Normalized pressure (0-1)
            rul_norm: Normalized RUL (0-1)
            current_cycle: Current operating cycle
            rul_cycles: Predicted remaining useful life (cycles)
        
        Returns:
            HealthAssessment with state and transition probabilities
        """
        current_state = self.classify_state(health_score)
        next_state_probs = self.get_transition_probabilities(current_state)
        
        assessment = HealthAssessment(
            asset_id=asset_id,
            current_state=current_state,
            health_score=health_score,
            vibration_norm=vibration_norm,
            temperature_norm=temperature_norm,
            pressure_norm=pressure_norm,
            rul_norm=rul_norm,
            next_state_probabilities=next_state_probs,
            current_cycle=current_cycle,
            rul_cycles=rul_cycles
        )
        
        return assessment
    
    def forecast_state_sequence(self, initial_state: HealthState, 
                               steps: int = 10) -> list:
        """
        Forecast asset state evolution using Markov chain.
        
        Args:
            initial_state: Starting health state
            steps: Number of steps to forecast
        
        Returns:
            List of (state, probability) tuples for each step
        """
        sequence = [(initial_state, 1.0)]
        current_state = initial_state
        
        for _ in range(steps - 1):
            probs = self.get_transition_probabilities(current_state)
            
            # For forecasting, we take the most likely next state
            # (you could also sample stochastically)
            next_state = max(probs.items(), key=lambda x: x[1])[0]
            next_prob = probs[next_state]
            
            sequence.append((next_state, next_prob))
            current_state = next_state
        
        return sequence
    
    def get_state_explanation(self, assessment: HealthAssessment) -> Dict:
        """
        Generate human-readable explanation of asset health assessment.
        
        Args:
            assessment: HealthAssessment object
        
        Returns:
            Dict with explanation details
        """
        state_name = assessment.current_state.name
        
        # Determine primary driver of health score
        drivers = [
            ('Vibration', assessment.vibration_norm, 0.3),
            ('Temperature', assessment.temperature_norm, 0.2),
            ('Pressure', assessment.pressure_norm, 0.2),
            ('RUL Depletion', 1.0 - assessment.rul_norm, 0.3)
        ]
        
        # Sort by weighted contribution
        drivers_sorted = sorted(
            drivers, key=lambda x: x[1] * x[2], reverse=True
        )
        
        top_driver = drivers_sorted[0][0]
        
        explanation = {
            'asset_id': assessment.asset_id,
            'current_state': state_name,
            'health_score': round(assessment.health_score, 2),
            'rul_cycles_remaining': round(assessment.rul_cycles, 1),
            'top_risk_driver': top_driver,
            'transition_probabilities': {
                s.name: round(p, 3) 
                for s, p in assessment.next_state_probabilities.items()
            },
            'forecast_10_step': [
                s.name for s, _ in self.forecast_state_sequence(
                    assessment.current_state, steps=10
                )
            ]
        }
        
        return explanation
    
    @staticmethod
    def get_transition_matrix() -> np.ndarray:
        """Return the reference transition matrix."""
        return HealthStateClassifier.TRANSITION_MATRIX.copy()


class HealthStateVisualizer:
    """Helper for creating state visualization data."""
    
    @staticmethod
    def create_state_distribution_data(assessments: list) -> pd.DataFrame:
        """
        Create summary of asset distribution across health states.
        
        Args:
            assessments: List of HealthAssessment objects
        
        Returns:
            DataFrame with state counts
        """
        state_counts = {}
        for state in HealthState:
            state_counts[state.name] = 0
        
        for assessment in assessments:
            state_counts[assessment.current_state.name] += 1
        
        return pd.DataFrame([state_counts]).T.reset_index().rename(
            columns={'index': 'State', 0: 'Count'}
        )
    
    @staticmethod
    def create_transition_probability_data(assessment: HealthAssessment) -> pd.DataFrame:
        """
        Create visualization data for state transition probabilities.
        
        Args:
            assessment: HealthAssessment object
        
        Returns:
            DataFrame with transition probabilities
        """
        data = []
        for state, prob in assessment.next_state_probabilities.items():
            data.append({
                'Next State': state.name,
                'Probability': prob,
                'Percentage': f"{prob*100:.1f}%"
            })
        
        return pd.DataFrame(data)
