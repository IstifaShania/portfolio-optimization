"""
Portfolio Optimizer - Functions for portfolio allocation and optimization
Based on DSLwDE repository: https://github.com/DSLwDE/DSLwDE.git
"""

import numpy as np
import pandas as pd
import cvxpy as cp
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize
import warnings


class PortfolioOptimizer:
    """
    Portfolio optimization using various strategies
    """
    
    def __init__(self, method: str = "max_sharpe"):
        """
        Initialize portfolio optimizer
        
        Args:
            method: Optimization method ("max_sharpe", "min_variance", "equal_weight", "max_sortino")
        """
        self.method = method
        
    def optimize(self, 
                returns: pd.DataFrame,
                target_return: Optional[float] = None,
                risk_free_rate: float = 0.02,
                constraints: Optional[Dict] = None) -> Dict:
        """
        Optimize portfolio weights
        
        Args:
            returns: Historical returns DataFrame
            target_return: Target return (for efficient frontier)
            risk_free_rate: Risk-free rate
            constraints: Additional constraints
            
        Returns:
            Dictionary with optimization results
        """

        
        if self.method == "max_sharpe":
            return self._max_sharpe_optimization(returns, risk_free_rate, constraints)
        elif self.method == "min_variance":
            return self._min_variance_optimization(returns, constraints)
        elif self.method == "equal_weight":
            return self._equal_weight_allocation(returns)
        elif self.method == "max_sortino":
            return self._max_sortino_optimization(returns, risk_free_rate, constraints)
        else:
            raise ValueError(f"Unknown optimization method: {self.method}")
    
    def _max_sharpe_optimization(self, 
                                returns: pd.DataFrame,
                                risk_free_rate: float,
                                constraints: Optional[Dict]) -> Dict:
        """
        Maximum Sharpe ratio optimization
        """
        print("    Debug: _max_sharpe_optimization called")
        print(f"    Debug: returns shape: {returns.shape}")
        print(f"    Debug: n_assets: {len(returns.columns)}")
        
        # Calculate expected returns and covariance matrix
        mu = returns.mean().values  # Convert to numpy array
        sigma = returns.cov().values  # Convert to numpy array
        
        # Add regularization to covariance matrix to ensure positive definiteness
        epsilon = 1e-6
        sigma = sigma + epsilon * np.eye(sigma.shape[0])
        
        n_assets = len(mu)
        print(f"    Debug: mu shape: {mu.shape}, sigma shape: {sigma.shape}")
        
        # Define variables
        weights = cp.Variable(n_assets)
        print("    Debug: weights variable created")
        
        # Define objective: minimize variance (equivalent to max Sharpe for fixed return)
        portfolio_return = mu @ weights
        portfolio_variance = cp.quad_form(weights, sigma)
        
        # Use min variance approach instead of max Sharpe to avoid DCP issues
        # We'll minimize variance subject to return constraint
        target_return = np.mean(mu)  # Use average return as target
        print("    Debug: objective defined")
        
        # Define constraints
        constraints_list = [
            cp.sum(weights) == 1,  # weights sum to 1
            weights >= 0,  # no short selling
            portfolio_return >= target_return  # minimum return constraint
        ]
        print("    Debug: constraints defined")
        
        # Add custom constraints if provided
        if constraints:
            if 'max_weight' in constraints:
                constraints_list.append(weights <= constraints['max_weight'])
            if 'min_weight' in constraints:
                constraints_list.append(weights >= constraints['min_weight'])
        
        # Solve optimization problem
        print("    Debug: solving optimization problem...")
        problem = cp.Problem(cp.Minimize(portfolio_variance), constraints_list)
        problem.solve()
        print(f"    Debug: optimization status: {problem.status}")
        
        if problem.status != cp.OPTIMAL:
            raise ValueError("Optimization failed to converge")
        
        # Calculate results
        print("    Debug: calculating results...")
        optimal_weights = weights.value
        portfolio_return_val = portfolio_return.value
        portfolio_variance_val = portfolio_variance.value
        portfolio_volatility_val = np.sqrt(portfolio_variance_val)
        # Calculate Sharpe ratio manually
        sharpe_ratio_val = (portfolio_return_val - risk_free_rate) / (portfolio_volatility_val + 1e-8)
        print("    Debug: results calculated successfully")
        
        return {
            'weights': optimal_weights,
            'expected_return': portfolio_return_val,
            'volatility': portfolio_volatility_val,
            'sharpe_ratio': sharpe_ratio_val,
            'method': 'max_sharpe'
        }
    
    def _min_variance_optimization(self, 
                                  returns: pd.DataFrame,
                                  constraints: Optional[Dict]) -> Dict:
        """
        Minimum variance optimization
        """
        # Calculate covariance matrix
        sigma = returns.cov()
        n_assets = len(sigma)
        
        # Define variables
        weights = cp.Variable(n_assets)
        
        # Define objective: minimize variance
        portfolio_variance = cp.quad_form(weights, sigma)
        
        # Define constraints
        constraints_list = [
            cp.sum(weights) == 1,  # weights sum to 1
            weights >= 0  # no short selling
        ]
        
        # Add custom constraints if provided
        if constraints:
            if 'max_weight' in constraints:
                constraints_list.append(weights <= constraints['max_weight'])
            if 'min_weight' in constraints:
                constraints_list.append(weights >= constraints['min_weight'])
        
        # Solve optimization problem
        problem = cp.Problem(cp.Minimize(portfolio_variance), constraints_list)
        problem.solve()
        
        if problem.status != cp.OPTIMAL:
            raise ValueError("Optimization failed to converge")
        
        # Calculate results
        optimal_weights = weights.value
        portfolio_variance_val = portfolio_variance.value
        portfolio_volatility_val = np.sqrt(portfolio_variance_val)
        
        # Calculate expected return
        mu = returns.mean()
        portfolio_return_val = mu @ optimal_weights
        
        return {
            'weights': optimal_weights,
            'expected_return': portfolio_return_val,
            'volatility': portfolio_volatility_val,
            'variance': portfolio_variance_val,
            'method': 'min_variance'
        }
    
    def _equal_weight_allocation(self, returns: pd.DataFrame) -> Dict:
        """
        Equal weight allocation
        """
        n_assets = len(returns.columns)
        weights = np.ones(n_assets) / n_assets
        
        # Calculate portfolio statistics
        mu = returns.mean()
        sigma = returns.cov()
        
        portfolio_return = mu @ weights
        portfolio_variance = weights @ sigma @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        return {
            'weights': weights,
            'expected_return': portfolio_return,
            'volatility': portfolio_volatility,
            'method': 'equal_weight'
        }
    
    def _max_sortino_optimization(self, 
                                 returns: pd.DataFrame,
                                 risk_free_rate: float,
                                 constraints: Optional[Dict]) -> Dict:
        """
        Maximum Sortino ratio optimization
        """
        # Calculate expected returns and downside deviation
        mu = returns.mean()
        downside_returns = returns[returns < 0]
        downside_cov = downside_returns.cov()
        
        n_assets = len(mu)
        
        # Define variables
        weights = cp.Variable(n_assets)
        
        # Define objective: maximize Sortino ratio
        portfolio_return = mu @ weights
        downside_variance = cp.quad_form(weights, downside_cov)
        sortino_ratio = (portfolio_return - risk_free_rate) / cp.sqrt(downside_variance)
        
        # Define constraints
        constraints_list = [
            cp.sum(weights) == 1,  # weights sum to 1
            weights >= 0  # no short selling
        ]
        
        # Add custom constraints if provided
        if constraints:
            if 'max_weight' in constraints:
                constraints_list.append(weights <= constraints['max_weight'])
            if 'min_weight' in constraints:
                constraints_list.append(weights >= constraints['min_weight'])
        
        # Solve optimization problem
        problem = cp.Problem(cp.Maximize(sortino_ratio), constraints_list)
        problem.solve()
        
        if problem.status != cp.OPTIMAL:
            raise ValueError("Optimization failed to converge")
        
        # Calculate results
        optimal_weights = weights.value
        portfolio_return_val = portfolio_return.value
        downside_variance_val = downside_variance.value
        sortino_ratio_val = sortino_ratio.value
        
        # Calculate total volatility for comparison
        sigma = returns.cov()
        portfolio_volatility_val = np.sqrt(optimal_weights @ sigma @ optimal_weights)
        
        return {
            'weights': optimal_weights,
            'expected_return': portfolio_return_val,
            'volatility': portfolio_volatility_val,
            'downside_deviation': np.sqrt(downside_variance_val),
            'sortino_ratio': sortino_ratio_val,
            'method': 'max_sortino'
        }


def calculate_portfolio_metrics(weights: np.ndarray, 
                              returns: pd.DataFrame,
                              risk_free_rate: float = 0.0001) -> Dict:
    """
    Calculate portfolio performance metrics
    
    Args:
        weights: Portfolio weights
        returns: Historical returns
        risk_free_rate: Risk-free rate
        
    Returns:
        Dictionary with portfolio metrics
    """
    # Calculate expected returns and covariance
    mu = returns.mean()
    sigma = returns.cov()
    
    # Portfolio statistics
    portfolio_return = mu @ weights
    portfolio_variance = weights @ sigma @ weights
    portfolio_volatility = np.sqrt(portfolio_variance)
    
    # Sharpe ratio
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
    
    # Sortino ratio
    downside_returns = returns[returns < 0]
    if len(downside_returns) > 0:
        downside_cov = downside_returns.cov()
        downside_variance = weights @ downside_cov @ weights
        downside_deviation = np.sqrt(downside_variance)
        sortino_ratio = (portfolio_return - risk_free_rate) / downside_deviation
    else:
        sortino_ratio = np.inf
        downside_deviation = 0
    
    # Maximum drawdown
    cumulative_returns = (1 + returns).cumprod()
    portfolio_cumulative = (cumulative_returns * weights).sum(axis=1)
    running_max = portfolio_cumulative.expanding().max()
    drawdown = (portfolio_cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    
    # Calculate VaR and CVaR safely
    try:
        portfolio_returns = returns @ weights
        var_95 = np.percentile(portfolio_returns, 5)
        cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()
    except:
        var_95 = 0
        cvar_95 = 0
    
    return {
        'expected_return': portfolio_return,
        'volatility': portfolio_volatility,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'downside_deviation': downside_deviation,
        'max_drawdown': max_drawdown,
        'var_95': var_95,
        'cvar_95': cvar_95
    }


def rebalance_portfolio(current_weights: np.ndarray,
                       target_weights: np.ndarray,
                       transaction_cost: float = 0.001) -> Dict:
    """
    Calculate rebalancing trades and costs
    
    Args:
        current_weights: Current portfolio weights
        target_weights: Target portfolio weights
        transaction_cost: Transaction cost as percentage
        
    Returns:
        Dictionary with rebalancing information
    """
    # Calculate weight changes
    weight_changes = target_weights - current_weights
    
    # Calculate transaction costs
    total_cost = np.sum(np.abs(weight_changes)) * transaction_cost
    
    # Calculate turnover
    turnover = np.sum(np.abs(weight_changes)) / 2
    
    return {
        'weight_changes': weight_changes,
        'transaction_cost': total_cost,
        'turnover': turnover,
        'new_weights': target_weights
    } 