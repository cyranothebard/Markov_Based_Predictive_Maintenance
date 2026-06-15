"""
Tests for data pipeline.

Validates:
- Data loading
- Feature normalization
- Health score calculation
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_pipeline import DataPipeline


class TestDataPipelineNormalization:
    """Test feature normalization."""
    
    def test_normalize_dict(self):
        """Test normalization of dictionary features."""
        pipeline = DataPipeline()
        
        features = {
            'vibration': 2.5,
            'temperature': 80,
            'pressure': 125
        }
        
        normalized = pipeline.normalize_features(features)
        
        assert 0 <= normalized['vibration'] <= 1
        assert 0 <= normalized['temperature'] <= 1
        assert 0 <= normalized['pressure'] <= 1
    
    def test_normalize_dataframe(self):
        """Test normalization of DataFrame."""
        pipeline = DataPipeline()
        
        df = pd.DataFrame({
            'vibration': [0.5, 2.5, 4.0],
            'temperature': [65, 75, 90]
        })
        
        normalized = pipeline.normalize_features(df)
        
        assert (normalized['vibration'] >= 0).all()
        assert (normalized['vibration'] <= 1).all()
        assert (normalized['temperature'] >= 0).all()
        assert (normalized['temperature'] <= 1).all()
    
    def test_clipping_to_01_range(self):
        """Test values are clipped to 0-1."""
        pipeline = DataPipeline()
        
        features = {
            'vibration': 10,  # Exceeds max
            'temperature': 20  # Below min
        }
        
        normalized = pipeline.normalize_features(features)
        
        assert normalized['vibration'] <= 1.0
        assert normalized['temperature'] >= 0.0


class TestHealthScoreComputation:
    """Test health score calculation."""
    
    def test_perfect_health(self):
        """Test perfect health score."""
        pipeline = DataPipeline()
        
        score = pipeline.compute_health_score(
            vibration_norm=0.0,
            temperature_norm=0.0,
            pressure_norm=0.0,
            rul_norm=1.0
        )
        
        assert score > 95  # Almost 100
    
    def test_poor_health(self):
        """Test poor health score."""
        pipeline = DataPipeline()
        
        score = pipeline.compute_health_score(
            vibration_norm=1.0,
            temperature_norm=1.0,
            pressure_norm=1.0,
            rul_norm=0.0
        )
        
        assert score < 10  # Almost 0
    
    def test_degraded_health(self):
        """Test degraded health ranges."""
        pipeline = DataPipeline()
        
        # Moderate degradation
        score = pipeline.compute_health_score(
            vibration_norm=0.3,
            temperature_norm=0.4,
            pressure_norm=0.2,
            rul_norm=0.7
        )
        
        # Should be in degraded range (60-79)
        assert 60 < score < 80
    
    def test_health_score_bounded(self):
        """Test health score is always in 0-100 range."""
        pipeline = DataPipeline()
        
        # Test extreme cases
        for vib in [0, 0.5, 1.0]:
            for temp in [0, 0.5, 1.0]:
                for rul in [0, 0.5, 1.0]:
                    score = pipeline.compute_health_score(
                        vib, temp, 0.5, rul
                    )
                    assert 0 <= score <= 100


class TestAssetFeatures:
    """Test asset feature retrieval (requires data loaded)."""
    
    @pytest.mark.skip(reason="Requires demo data to be generated first")
    def test_get_latest_asset_state(self):
        """Test retrieving latest asset state."""
        pipeline = DataPipeline()
        pipeline.load_degradation_data()
        
        state = pipeline.get_latest_asset_state('Conveyor Drive A')
        
        assert state['asset_id'] == 'Conveyor Drive A'
        assert 'vibration' in state
        assert 'temperature' in state
        assert 'rul' in state


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
