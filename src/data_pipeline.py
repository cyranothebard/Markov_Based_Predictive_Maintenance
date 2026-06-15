"""
Data Pipeline - Load and normalize demo data for health state classification.

This module loads synthetic degradation data and optional operational context data
from CSV files and prepares features for the health state model.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class DataPipeline:
    """Load, normalize, and prepare data for health state modeling."""
    
    def __init__(self, data_dir='data/demo'):
        """
        Initialize data pipeline.
        
        Args:
            data_dir: Directory containing demo CSV files
        """
        self.data_dir = Path(data_dir)
        self.degradation_data = None
        self.operational_context = None
        self.normalized_data = None
        
    def load_degradation_data(self, filename='synthetic_degradation_data.csv'):
        """Load synthetic RUL degradation dataset."""
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset not found: {filepath}")
        
        self.degradation_data = pd.read_csv(filepath)
        print(f"✓ Loaded degradation data: {len(self.degradation_data)} records")
        return self.degradation_data
    
    def load_operational_context(self, machine_states_file='machine_states.csv',
                                 maintenance_file='maintenance_records.csv',
                                 production_file='erp_production_orders.csv'):
        """
        Load operational context data from the demo CSVs.
        
        These files provide manufacturing operations context around assets
        (maintenance history, production, line states).
        """
        context = {}
        
        # Load each file if it exists
        for fname, key in [(machine_states_file, 'machine_states'),
                          (maintenance_file, 'maintenance_records'),
                          (production_file, 'production_orders')]:
            filepath = self.data_dir / fname
            if filepath.exists():
                context[key] = pd.read_csv(filepath)
                print(f"✓ Loaded {key}: {len(context[key])} records")
        
        self.operational_context = context
        return context
    
    def get_latest_asset_state(self, asset_id):
        """
        Get the latest operational state for an asset.
        
        Args:
            asset_id: Asset identifier (e.g., 'Conveyor Drive A')
        
        Returns:
            dict with asset's latest feature values
        """
        if self.degradation_data is None:
            raise ValueError("Degradation data not loaded")
        
        asset_data = self.degradation_data[
            self.degradation_data['asset_id'] == asset_id
        ]
        
        if len(asset_data) == 0:
            raise ValueError(f"Asset not found: {asset_id}")
        
        # Get the last row (latest state)
        latest = asset_data.iloc[-1]
        
        return {
            'asset_id': latest['asset_id'],
            'cycle': int(latest['cycle']),
            'vibration': float(latest['vibration']),
            'temperature': float(latest['temperature']),
            'pressure': float(latest['pressure']),
            'operating_hours': float(latest['operating_hours']),
            'rul': float(latest['rul'])
        }
    
    def normalize_features(self, data):
        """
        Normalize features to 0-1 range using min-max scaling.
        
        Args:
            data: DataFrame or dict with features
        
        Returns:
            Normalized data (same type as input)
        """
        feature_ranges = {
            'vibration': (0, 5.0),
            'temperature': (50, 100),
            'pressure': (80, 160),
            'operating_hours': (0, 1000)
        }
        
        normalized = {}
        
        if isinstance(data, dict):
            for feature, (min_val, max_val) in feature_ranges.items():
                if feature in data:
                    normalized[feature] = (data[feature] - min_val) / (max_val - min_val)
                    normalized[feature] = np.clip(normalized[feature], 0, 1)
        
        elif isinstance(data, pd.DataFrame):
            normalized = data.copy()
            for feature, (min_val, max_val) in feature_ranges.items():
                if feature in normalized.columns:
                    normalized[feature] = (
                        (normalized[feature] - min_val) / (max_val - min_val)
                    )
                    normalized[feature] = normalized[feature].clip(0, 1)
        
        return normalized
    
    def compute_health_score(self, vibration_norm, temperature_norm, 
                            pressure_norm, rul_norm):
        """
        Compute composite health score from normalized features.
        
        Health Score = 100 - weighted_degradation_index
        
        Args:
            vibration_norm: Normalized vibration (0-1)
            temperature_norm: Normalized temperature (0-1)
            pressure_norm: Normalized pressure (0-1)
            rul_norm: Normalized RUL (0-1, where 1=full life, 0=failed)
        
        Returns:
            Health score (0-100)
        """
        # Weights for each feature (higher weight = more impact on health)
        weights = {
            'vibration': 0.3,
            'temperature': 0.2,
            'pressure': 0.2,
            'rul': 0.3  # RUL is the most direct indicator
        }
        
        # Degradation indices (inverted: higher = worse)
        vibration_degradation = vibration_norm * weights['vibration']
        temperature_degradation = temperature_norm * weights['temperature']
        pressure_degradation = pressure_norm * weights['pressure']
        # RUL is inverted (low RUL = high degradation)
        rul_degradation = (1.0 - rul_norm) * weights['rul']
        
        total_degradation = (
            vibration_degradation + temperature_degradation + 
            pressure_degradation + rul_degradation
        )
        
        health_score = (1.0 - total_degradation) * 100
        health_score = np.clip(health_score, 0, 100)
        
        return health_score
    
    def get_asset_features_with_health_score(self, asset_id):
        """
        Get all features for an asset including computed health score.
        
        Args:
            asset_id: Asset identifier
        
        Returns:
            dict with all features and health score
        """
        features = self.get_latest_asset_state(asset_id)
        
        # Normalize features
        norm_data = self.normalize_features(features)
        
        # Handle RUL normalization (scale to 500 cycle max)
        rul_norm = min(features['rul'] / 500.0, 1.0)
        
        # Compute health score
        health_score = self.compute_health_score(
            vibration_norm=norm_data['vibration'],
            temperature_norm=norm_data['temperature'],
            pressure_norm=norm_data['pressure'],
            rul_norm=rul_norm
        )
        
        features['health_score'] = health_score
        features['rul_normalized'] = rul_norm
        
        return features
    
    def get_all_assets_summary(self):
        """
        Get summary of all assets with their latest states and health scores.
        
        Returns:
            DataFrame with asset_id, latest features, and health scores
        """
        if self.degradation_data is None:
            raise ValueError("Degradation data not loaded")
        
        assets = self.degradation_data['asset_id'].unique()
        
        summaries = []
        for asset_id in sorted(assets):
            features = self.get_asset_features_with_health_score(asset_id)
            summaries.append(features)
        
        return pd.DataFrame(summaries)
