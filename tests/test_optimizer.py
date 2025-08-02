"""
Tests for portfolio optimizer
"""

import pytest
import numpy as np
import pandas as pd
from src.optimizer import PortfolioOptimizer, calculate_portfolio_metrics


class TestPortfolioOptimizer:
    """Test cases for PortfolioOptimizer class"""
    
    def test_init(self):
        """Test optimizer initialization"""
        optimizer = PortfolioOptimizer(method="max_sharpe")
        assert optimizer.method == "max_sharpe"
        
        optimizer = PortfolioOptimizer(method="min_variance")
        assert optimizer.method == "min_variance"
    
    def test_equal_weight_allocation(self):
        """Test equal weight allocation"""
        # Create sample returns data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        returns = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'GOOGL': np.random.normal(0.001, 0.02, 100),
            'MSFT': np.random.normal(0.001, 0.02, 100)
        }, index=dates)
        
        optimizer = PortfolioOptimizer(method="equal_weight")
        result = optimizer.optimize(returns)
        
        assert 'weights' in result
        assert 'expected_return' in result
        assert 'volatility' in result
        assert 'sharpe_ratio' in result
        
        # Check that weights sum to 1
        assert np.isclose(np.sum(result['weights']), 1.0)
        
        # Check that all weights are equal
        weights = result['weights']
        assert np.allclose(weights, weights[0])
    
    def test_invalid_method(self):
        """Test invalid optimization method"""
        optimizer = PortfolioOptimizer(method="invalid_method")
        
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        returns = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'GOOGL': np.random.normal(0.001, 0.02, 100)
        }, index=dates)
        
        with pytest.raises(ValueError):
            optimizer.optimize(returns)


class TestPortfolioMetrics:
    """Test cases for portfolio metrics calculation"""
    
    def test_calculate_portfolio_metrics(self):
        """Test portfolio metrics calculation"""
        # Create sample data
        weights = np.array([0.5, 0.5])
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        returns = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'GOOGL': np.random.normal(0.001, 0.02, 100)
        }, index=dates)
        
        metrics = calculate_portfolio_metrics(weights, returns)
        
        assert 'expected_return' in metrics
        assert 'volatility' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'sortino_ratio' in metrics
        assert 'max_drawdown' in metrics
        
        # Check that metrics are reasonable
        assert metrics['expected_return'] > 0
        assert metrics['volatility'] > 0
        assert metrics['sharpe_ratio'] > 0 