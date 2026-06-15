"""
RUL Prediction Module - Phase 3 Support

Estimate Remaining Useful Life (RUL) and failure probability.
"""

from typing import Tuple
import numpy as np


class RULPredictor:
    """Predict remaining useful life and failure probability."""
    
    @staticmethod
    def estimate_rul_from_health_score(health_score: float, 
                                      max_cycles: int = 500) -> float:
        """
        Estimate RUL based on health score.
        
        Inverse relationship: lower health score = shorter RUL
        
        Args:
            health_score: Current health score (0-100)
            max_cycles: Maximum lifespan (default 500)
        
        Returns:
            Estimated RUL in cycles
        """
        # Map health score to fraction of remaining life
        # health_score 100 = 100% life remaining (max_cycles)
        # health_score 0 = 0% life remaining (0 cycles)
        rul = (health_score / 100.0) * max_cycles
        
        # Add small noise for realism
        rul += np.random.normal(0, max_cycles * 0.01)
        
        return max(rul, 1)  # RUL never < 1
    
    @staticmethod
    def estimate_failure_probability_window(rul_cycles: float,
                                           window_days: int = 30,
                                           cycles_per_day: float = 10) -> float:
        """
        Estimate probability of failure within time window.
        
        Args:
            rul_cycles: Remaining useful life (cycles)
            window_days: Time window (days)
            cycles_per_day: Average cycles per operating day
        
        Returns:
            Failure probability (0-1)
        """
        cycles_in_window = window_days * cycles_per_day
        
        if rul_cycles <= 0:
            return 1.0
        
        # Probability that failure occurs before window closes
        # Simple exponential model
        probability = 1 - np.exp(-cycles_in_window / rul_cycles)
        
        return np.clip(probability, 0, 1)
    
    @staticmethod
    def forecast_rul_trajectory(current_rul: float, 
                               degradation_rate: float = 0.05,
                               steps: int = 10) -> list:
        """
        Forecast RUL over time periods.
        
        Args:
            current_rul: Current RUL in cycles
            degradation_rate: Rate of degradation per step (fraction)
            steps: Number of steps to forecast
        
        Returns:
            List of RUL values at each step
        """
        trajectory = [current_rul]
        rul = current_rul
        
        for _ in range(steps - 1):
            rul = rul * (1 - degradation_rate)
            rul = max(rul, 0)
            trajectory.append(rul)
        
        return trajectory


class FailureProbabilityCalculator:
    """Calculate failure probability using different models."""
    
    @staticmethod
    def exponential_model(rul: float, window_cycles: float) -> float:
        """
        Exponential failure model: P(failure) = 1 - exp(-window / RUL)
        
        Args:
            rul: Remaining useful life
            window_cycles: Cycles in prediction window
        
        Returns:
            Failure probability (0-1)
        """
        if rul <= 0:
            return 1.0
        return min(1 - np.exp(-window_cycles / rul), 1.0)
    
    @staticmethod
    def linear_model(rul: float, window_cycles: float) -> float:
        """
        Linear failure model: P(failure) = window_cycles / RUL (capped at 1.0)
        
        Args:
            rul: Remaining useful life
            window_cycles: Cycles in prediction window
        
        Returns:
            Failure probability (0-1)
        """
        if rul <= 0:
            return 1.0
        return min(window_cycles / rul, 1.0)
    
    @staticmethod
    def weibull_model(rul: float, window_cycles: float, 
                     shape_param: float = 1.5) -> float:
        """
        Weibull failure model.
        
        Args:
            rul: Remaining useful life (scale parameter)
            window_cycles: Cycles in prediction window
            shape_param: Shape parameter (default 1.5 for degrading systems)
        
        Returns:
            Failure probability (0-1)
        """
        if rul <= 0:
            return 1.0
        
        # CDF of Weibull distribution
        lambda_param = window_cycles / rul
        prob = 1 - np.exp(-(lambda_param ** shape_param))
        
        return np.clip(prob, 0, 1)
