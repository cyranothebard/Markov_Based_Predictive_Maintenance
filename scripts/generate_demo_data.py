"""
Generate synthetic RUL degradation dataset for demo.

This script creates a fallback demo dataset simulating equipment degradation
for the Predictive Maintenance Decision Intelligence system.

Dataset:
- 5 assets (Conveyor Drive A, Packaging Motor B, Compressor Unit C, 
  Pump Assembly D, Vision Cell Cooling Fan E)
- 500 cycles per asset
- Features: vibration, temperature, pressure, operating_hours
- Target: RUL (Remaining Useful Life in cycles)
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_rul_degradation_dataset(n_assets=5, cycles_per_asset=500, seed=42):
    """
    Generate synthetic degradation dataset with realistic RUL patterns.
    
    Args:
        n_assets: Number of assets
        cycles_per_asset: Cycles per asset
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with columns: asset_id, cycle, vibration, temperature, 
                               pressure, operating_hours, rul
    """
    np.random.seed(seed)
    
    asset_names = [
        "Conveyor Drive A",
        "Packaging Motor B",
        "Compressor Unit C",
        "Pump Assembly D",
        "Vision Cell Cooling Fan E"
    ]
    
    data = []
    
    for asset_idx, asset_name in enumerate(asset_names):
        # Create degradation curve for this asset
        cycles = np.arange(1, cycles_per_asset + 1)
        
        # Baseline values (start healthy)
        baseline_vibration = 0.2 + np.random.uniform(-0.05, 0.05)
        baseline_temperature = 65 + np.random.normal(0, 2)
        baseline_pressure = 100 + np.random.normal(0, 3)
        
        # Max values (failure threshold)
        max_vibration = 4.5
        max_temperature = 95
        max_pressure = 150
        
        # Degradation curves (nonlinear, realistic)
        degradation_factor = (cycles / cycles_per_asset) ** 1.5
        
        vibration = baseline_vibration + degradation_factor * (max_vibration - baseline_vibration)
        vibration += np.random.normal(0, 0.15, len(cycles))  # Add noise
        vibration = np.clip(vibration, 0.1, max_vibration)
        
        temperature = baseline_temperature + degradation_factor * (max_temperature - baseline_temperature)
        temperature += np.random.normal(0, 1.5, len(cycles))
        temperature = np.clip(temperature, 50, max_temperature)
        
        pressure = baseline_pressure + degradation_factor * (max_pressure - baseline_pressure)
        pressure += np.random.normal(0, 2, len(cycles))
        pressure = np.clip(pressure, 80, max_pressure)
        
        operating_hours = cycles * np.random.uniform(0.8, 1.2, 1)[0]
        
        # RUL: Remaining cycles until failure (inverse of degradation factor)
        rul = (cycles_per_asset - cycles) + np.random.normal(0, 5, len(cycles))
        rul = np.maximum(rul, 1)  # RUL never < 1
        
        # Create DataFrame for this asset
        asset_data = pd.DataFrame({
            'asset_id': asset_name,
            'cycle': cycles,
            'vibration': vibration,
            'temperature': temperature,
            'pressure': pressure,
            'operating_hours': operating_hours,
            'rul': rul
        })
        
        data.append(asset_data)
    
    # Combine all assets
    df = pd.concat(data, ignore_index=True)
    
    return df


def save_demo_dataset(output_dir='data/demo'):
    """Save generated dataset as CSV."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate dataset
    df = generate_rul_degradation_dataset(n_assets=5, cycles_per_asset=500)
    
    # Save
    csv_file = output_path / 'synthetic_degradation_data.csv'
    df.to_csv(csv_file, index=False)
    print(f"✓ Dataset generated: {csv_file}")
    print(f"  Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDataset summary:")
    print(df.describe())
    
    return df


if __name__ == '__main__':
    save_demo_dataset()
