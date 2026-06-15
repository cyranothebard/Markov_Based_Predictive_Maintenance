"""
Tests for Phase 2 - Health State Layer.

Validates:
- Health state classification
- Data normalization
- Transition probability calculation
- Feature computation
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.health_state_model import (
    HealthState, HealthStateClassifier, HealthAssessment
)
from src.data_pipeline import DataPipeline


class TestHealthStateClassification:
    """Test health state classification."""
    
    def test_classify_healthy(self):
        """Test classification of HEALTHY state."""
        classifier = HealthStateClassifier()
        state = classifier.classify_state(health_score=90)
        assert state == HealthState.HEALTHY
    
    def test_classify_degraded(self):
        """Test classification of DEGRADED state."""
        classifier = HealthStateClassifier()
        state = classifier.classify_state(health_score=70)
        assert state == HealthState.DEGRADED
    
    def test_classify_critical(self):
        """Test classification of CRITICAL state."""
        classifier = HealthStateClassifier()
        state = classifier.classify_state(health_score=45)
        assert state == HealthState.CRITICAL
    
    def test_classify_failure(self):
        """Test classification of FAILURE state."""
        classifier = HealthStateClassifier()
        state = classifier.classify_state(health_score=15)
        assert state == HealthState.FAILURE
    
    def test_boundary_conditions(self):
        """Test boundary conditions."""
        classifier = HealthStateClassifier()
        
        # Lower bound of HEALTHY
        assert classifier.classify_state(80) == HealthState.HEALTHY
        # Upper bound of HEALTHY
        assert classifier.classify_state(100) == HealthState.HEALTHY
        # Lower bound of DEGRADED
        assert classifier.classify_state(60) == HealthState.DEGRADED
        # Upper bound of DEGRADED
        assert classifier.classify_state(79) == HealthState.DEGRADED


class TestTransitionMatrix:
    """Test Markov transition matrix."""
    
    def test_transition_matrix_shape(self):
        """Test transition matrix has correct shape."""
        classifier = HealthStateClassifier()
        matrix = classifier.get_transition_matrix()
        assert matrix.shape == (4, 4)
    
    def test_transition_probabilities_sum_to_one(self):
        """Test each row sums to 1."""
        classifier = HealthStateClassifier()
        matrix = classifier.get_transition_matrix()
        
        row_sums = matrix.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(4))
    
    def test_failure_is_absorbing_state(self):
        """Test FAILURE state is absorbing (stays in failure)."""
        classifier = HealthStateClassifier()
        probs = classifier.get_transition_probabilities(HealthState.FAILURE)
        
        assert probs[HealthState.FAILURE] == 1.0
        assert probs[HealthState.CRITICAL] == 0.0
        assert probs[HealthState.DEGRADED] == 0.0
        assert probs[HealthState.HEALTHY] == 0.0


class TestHealthAssessment:
    """Test full health assessment."""
    
    def test_classify_asset(self):
        """Test asset classification workflow."""
        classifier = HealthStateClassifier()
        
        assessment = classifier.classify_asset(
            asset_id='Test Asset',
            health_score=75,
            vibration_norm=0.3,
            temperature_norm=0.4,
            pressure_norm=0.2,
            rul_norm=0.6,
            current_cycle=250,
            rul_cycles=300
        )
        
        assert assessment.asset_id == 'Test Asset'
        assert assessment.current_state == HealthState.DEGRADED
        assert assessment.health_score == 75
        assert len(assessment.next_state_probabilities) == 4
    
    def test_assessment_has_valid_probabilities(self):
        """Test assessment probabilities are valid."""
        classifier = HealthStateClassifier()
        
        assessment = classifier.classify_asset(
            asset_id='Test',
            health_score=50,
            vibration_norm=0.5,
            temperature_norm=0.5,
            pressure_norm=0.5,
            rul_norm=0.5,
            current_cycle=100,
            rul_cycles=200
        )
        
        # All probabilities should sum to 1
        total_prob = sum(assessment.next_state_probabilities.values())
        assert abs(total_prob - 1.0) < 0.0001


class TestStateForecasting:
    """Test Markov chain forecasting."""
    
    def test_forecast_sequence_length(self):
        """Test forecast sequence length."""
        classifier = HealthStateClassifier()
        
        sequence = classifier.forecast_state_sequence(
            HealthState.HEALTHY, steps=10
        )
        
        assert len(sequence) == 10
    
    def test_healthy_to_degraded_path(self):
        """Test degradation path from HEALTHY."""
        classifier = HealthStateClassifier()
        
        sequence = classifier.forecast_state_sequence(
            HealthState.HEALTHY, steps=5
        )
        
        states = [s[0] for s in sequence]
        
        # Should start with HEALTHY
        assert states[0] == HealthState.HEALTHY
        # Should eventually move to DEGRADED or stay HEALTHY
        # (not jump directly to CRITICAL or FAILURE)


class TestDataPipeline:
    """Test data pipeline functionality."""
    
    def test_health_score_computation(self):
        """Test health score computation."""
        pipeline = DataPipeline()
        
        score = pipeline.compute_health_score(
            vibration_norm=0.2,
            temperature_norm=0.3,
            pressure_norm=0.1,
            rul_norm=0.8
        )
        
        assert 0 <= score <= 100
        # High RUL and low feature norms should give high health score
        assert score > 70
    
    def test_feature_normalization(self):
        """Test feature normalization."""
        pipeline = DataPipeline()
        
        features = {
            'vibration': 2.0,
            'temperature': 75,
            'pressure': 120,
            'operating_hours': 500
        }
        
        normalized = pipeline.normalize_features(features)
        
        # All values should be between 0 and 1
        assert 0 <= normalized['vibration'] <= 1
        assert 0 <= normalized['temperature'] <= 1
        assert 0 <= normalized['pressure'] <= 1
        assert 0 <= normalized['operating_hours'] <= 1


class TestStateExplanation:
    """Test explanation generation."""
    
    def test_explanation_creation(self):
        """Test explanation can be created."""
        classifier = HealthStateClassifier()
        
        assessment = classifier.classify_asset(
            asset_id='Test Asset',
            health_score=65,
            vibration_norm=0.4,
            temperature_norm=0.5,
            pressure_norm=0.3,
            rul_norm=0.7,
            current_cycle=200,
            rul_cycles=280
        )
        
        explanation = classifier.get_state_explanation(assessment)
        
        assert explanation['asset_id'] == 'Test Asset'
        assert explanation['current_state'] == 'DEGRADED'
        assert 'top_risk_driver' in explanation
        assert 'transition_probabilities' in explanation
        assert 'forecast_10_step' in explanation


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
