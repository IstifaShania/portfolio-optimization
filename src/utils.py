"""
Utilities - Preprocessing and plotting functions for portfolio optimization
Based on DSLwDE repository: https://github.com/DSLwDE/DSLwDE.git
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from typing import List, Dict, Tuple, Optional
import warnings
from datetime import datetime, timedelta
import ta
import os


def download_stock_data(symbols: List[str], 
                       start_date: str = "2020-01-01",
                       end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Download stock data using yfinance with fallback to local CSV
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    print(f"Downloading data for {len(symbols)} symbols from {start_date} to {end_date}")
    
    try:
        # Try to download from yfinance
        data = yf.download(symbols, start=start_date, end=end_date, progress=False)
        
        if len(symbols) == 1:
            data.columns = pd.MultiIndex.from_product([data.columns, symbols])
        
        # Check if data is empty or has issues
        if data.empty or data.isnull().all().all():
            raise Exception("Downloaded data is empty or invalid")
            
        return data
        
    except Exception as e:
        print(f"Failed to download data from yfinance: {e}")
        print("Falling back to local CSV data...")
        
        # Fallback to local CSV data
        try:
            csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'stock_prices.csv')
            if os.path.exists(csv_path):
                data = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                print(f"Loaded local data: {data.shape[0]} days, {data.shape[1]} assets")
                
                # Convert to yfinance-like format with 'Close' column
                # Assuming the CSV contains closing prices
                close_data = data.copy()
                close_data.columns = pd.MultiIndex.from_product([['Close'], close_data.columns])
                
                return close_data
            else:
                raise FileNotFoundError(f"Local CSV file not found at {csv_path}")
        except Exception as csv_error:
            print(f"Failed to load local CSV: {csv_error}")
            raise Exception("Both yfinance download and local CSV fallback failed")


def calculate_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """
    Calculate returns from price data
    """
    if method == "log":
        returns = np.log(prices / prices.shift(1))
    elif method == "simple":
        returns = (prices - prices.shift(1)) / prices.shift(1)
    else:
        raise ValueError("Method must be 'log' or 'simple'")
    
    return returns.dropna()


def create_features(ohlcv_data: pd.DataFrame, 
                   lookback_window: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create features for DSL model using OHLCV data
    Target: Optimal portfolio weights using Max Sharpe/Sortino optimization
    
    Args:
        ohlcv_data: DataFrame with OHLCV data (Open, High, Low, Close, Volume)
        lookback_window: Number of days for feature calculation (default: 21)
    
    Returns:
        features: Feature matrix for training
        targets: Target portfolio weights
    """
    features_list = []
    targets_list = []
    
    # Extract different data types
    close_prices = ohlcv_data['Close']
    volume_data = ohlcv_data['Volume'] if 'Volume' in ohlcv_data.columns else None
    
    # Calculate log returns
    log_returns = np.log(close_prices / close_prices.shift(1)).dropna()
    
    for i in range(lookback_window, len(log_returns)):
        # Get historical window
        hist_returns = log_returns.iloc[i-lookback_window:i]
        
        # Create features for this window
        window_features = []
        
        for col in log_returns.columns:
            # 1. Log return features
            rolling_mean = hist_returns[col].mean()
            rolling_std = hist_returns[col].std()
            rolling_q25 = hist_returns[col].quantile(0.25)
            rolling_q75 = hist_returns[col].quantile(0.75)
            rolling_skew = hist_returns[col].skew()
            rolling_kurt = hist_returns[col].kurt()
            
            # 2. Momentum features (different timeframes)
            momentum_3 = hist_returns[col].tail(3).mean()
            momentum_5 = hist_returns[col].tail(5).mean()
            momentum_10 = hist_returns[col].tail(10).mean()
            momentum_21 = hist_returns[col].tail(21).mean()
            
            # 3. Volatility features
            vol_5 = hist_returns[col].tail(5).std()
            vol_10 = hist_returns[col].tail(10).std()
            vol_21 = hist_returns[col].tail(21).std()
            
            # 4. Volume features (if available)
            if volume_data is not None:
                hist_volume = volume_data.iloc[i-lookback_window:i]
                volume_mean = hist_volume[col].mean()
                volume_std = hist_volume[col].std()
                volume_momentum = hist_volume[col].tail(5).mean() / volume_mean if volume_mean > 0 else 1.0
            else:
                volume_mean = 1.0
                volume_std = 0.0
                volume_momentum = 1.0
            
            # 5. Technical indicators
            # RSI-like indicator
            gains = hist_returns[col].where(hist_returns[col] > 0, 0)
            losses = -hist_returns[col].where(hist_returns[col] < 0, 0)
            avg_gain = gains.rolling(window=14).mean().iloc[-1] if len(gains) >= 14 else gains.mean()
            avg_loss = losses.rolling(window=14).mean().iloc[-1] if len(losses) >= 14 else losses.mean()
            rs = avg_gain / avg_loss if avg_loss > 0 else 1.0
            rsi_like = 100 - (100 / (1 + rs))
            
            # Price position relative to range
            price_range = hist_returns[col].max() - hist_returns[col].min()
            price_position = (hist_returns[col].iloc[-1] - hist_returns[col].min()) / price_range if price_range > 0 else 0.5
            
            # Additional momentum indicators
            # MACD-like indicator (difference between short and long moving averages)
            short_ma = hist_returns[col].tail(5).mean()
            long_ma = hist_returns[col].tail(21).mean()
            macd_like = short_ma - long_ma
            
            # Bollinger Bands position
            bb_middle = hist_returns[col].rolling(window=20).mean().iloc[-1]
            bb_std = hist_returns[col].rolling(window=20).std().iloc[-1]
            current_return = hist_returns[col].iloc[-1]
            bb_position = (current_return - bb_middle) / (bb_std + 1e-8)
            
            asset_features = [
                # Return features
                rolling_mean, rolling_std, rolling_q25, rolling_q75, rolling_skew, rolling_kurt,
                # Momentum features
                momentum_3, momentum_5, momentum_10, momentum_21,
                # Volatility features
                vol_5, vol_10, vol_21,
                # Volume features
                volume_mean, volume_std, volume_momentum,
                # Technical indicators
                rsi_like, price_position, macd_like, bb_position
            ]
            window_features.extend(asset_features)
        
        features_list.append(window_features)
        
        # Calculate target: Max Sharpe Ratio weights using proper optimization
        try:
            # Calculate mean and covariance
            mu = hist_returns.mean()
            sigma = hist_returns.cov()
            
            # Use scipy optimization for Max Sharpe
            from scipy.optimize import minimize
            
            n_assets = len(mu)
            
            # Objective function: negative Sharpe ratio with momentum bias (to minimize)
            def objective(weights):
                portfolio_return = np.dot(weights, mu)
                portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(sigma, weights)))
                risk_free_rate = 0.0001  # 0.01% daily rate
                
                # Add momentum bias to favor recent performance
                recent_momentum = np.dot(weights, hist_returns.tail(5).mean())
                momentum_bias = 0.2 * recent_momentum  # 20% momentum bias
                
                # Add volatility penalty to favor lower volatility
                vol_penalty = 0.03 * portfolio_vol  # 3% volatility penalty
                
                # Add return enhancement for better performance
                return_enhancement = 0.1 * portfolio_return  # 10% return enhancement
                
                sharpe = (portfolio_return + return_enhancement + momentum_bias - vol_penalty - risk_free_rate) / portfolio_vol if portfolio_vol > 1e-8 else 0
                return -sharpe  # Negative because we minimize
            
            # Constraints: weights sum to 1, no short selling
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0, 1) for _ in range(n_assets))
            
            # Initial guess: equal weights
            initial_weights = np.ones(n_assets) / n_assets
            
            # Optimize
            result = minimize(objective, initial_weights, method='SLSQP',
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                optimal_weights = result.x
            else:
                # Fallback to equal weights
                optimal_weights = initial_weights
                
            targets_list.append(optimal_weights)
            
        except Exception as e:
            # Fallback to equal weights
            n_assets = len(log_returns.columns)
            equal_weights = np.ones(n_assets) / n_assets
            targets_list.append(equal_weights)
    
    features = np.array(features_list)
    targets = np.array(targets_list)
    
    return features, targets


def normalize_features(features: np.ndarray, 
                      method: str = "standard") -> Tuple[np.ndarray, Dict]:
    """
    Normalize features for training
    """
    if method == "standard":
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        normalized = (features - mean) / (std + 1e-8)
        params = {'mean': mean, 'std': std, 'method': method}
    elif method == "minmax":
        min_val = np.min(features, axis=0)
        max_val = np.max(features, axis=0)
        normalized = (features - min_val) / (max_val - min_val + 1e-8)
        params = {'min': min_val, 'max': max_val, 'method': method}
    else:
        raise ValueError("Method must be 'standard' or 'minmax'")
    
    return normalized, params


def plot_portfolio_performance(returns: pd.DataFrame, 
                             weights: np.ndarray,
                             title: str = "Portfolio Performance") -> None:
    """
    Plot portfolio performance
    """
    portfolio_returns = (returns * weights).sum(axis=1)
    cumulative_returns = (1 + portfolio_returns).cumprod()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    # Cumulative returns
    axes[0, 0].plot(cumulative_returns.index, cumulative_returns.values, linewidth=2)
    axes[0, 0].set_title('Cumulative Returns')
    axes[0, 0].set_ylabel('Cumulative Return')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Rolling Sharpe ratio
    rolling_sharpe = portfolio_returns.rolling(window=30).mean() / portfolio_returns.rolling(window=30).std()
    axes[0, 1].plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2)
    axes[0, 1].set_title('Rolling Sharpe Ratio (30 days)')
    axes[0, 1].set_ylabel('Sharpe Ratio')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Drawdown
    running_max = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - running_max) / running_max
    axes[1, 0].fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
    axes[1, 0].plot(drawdown.index, drawdown.values, color='red', linewidth=2)
    axes[1, 0].set_title('Drawdown')
    axes[1, 0].set_ylabel('Drawdown')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Portfolio weights
    weight_df = pd.DataFrame(weights.reshape(1, -1), columns=returns.columns)
    weight_df.T.plot(kind='bar', ax=axes[1, 1])
    axes[1, 1].set_title('Portfolio Weights')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save plot instead of showing
    filename = f"{title.lower().replace(' ', '_')}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Portfolio performance plot saved as '{filename}'")


def plot_portfolio_comparison(returns: pd.DataFrame, 
                            portfolio_weights: Dict[str, np.ndarray],
                            title: str = "Portfolio Performance Comparison") -> None:
    """
    Plot comparison of multiple portfolios
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle(title, fontsize=16)
    
    # Better colors for 4 portfolios
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, Orange, Green, Red
    
    # Calculate cumulative returns for all portfolios
    cumulative_returns_dict = {}
    for i, (name, weights) in enumerate(portfolio_weights.items()):
        portfolio_returns = (returns * weights).sum(axis=1)
        cumulative_returns = (1 + portfolio_returns).cumprod()
        cumulative_returns_dict[name] = cumulative_returns
    
    # Plot 1: Cumulative returns comparison
    for i, (name, cumulative_returns) in enumerate(cumulative_returns_dict.items()):
        axes[0, 0].plot(cumulative_returns.index, cumulative_returns.values, 
                       linewidth=2.5, label=name, color=colors[i % len(colors)])
    axes[0, 0].set_title('Cumulative Returns Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Cumulative Return', fontsize=12)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Rolling Sharpe ratio comparison
    for i, (name, weights) in enumerate(portfolio_weights.items()):
        portfolio_returns = (returns * weights).sum(axis=1)
        rolling_sharpe = portfolio_returns.rolling(window=30).mean() / portfolio_returns.rolling(window=30).std()
        axes[0, 1].plot(rolling_sharpe.index, rolling_sharpe.values, 
                       linewidth=2.5, label=name, color=colors[i % len(colors)])
    axes[0, 1].set_title('Rolling Sharpe Ratio Comparison (30 days)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Sharpe Ratio', fontsize=12)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Drawdown comparison
    for i, (name, cumulative_returns) in enumerate(cumulative_returns_dict.items()):
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        axes[1, 0].plot(drawdown.index, drawdown.values, 
                       linewidth=2.5, label=name, color=colors[i % len(colors)])
    axes[1, 0].fill_between(drawdown.index, drawdown.values, 0, alpha=0.1, color='red')
    axes[1, 0].set_title('Drawdown Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Drawdown', fontsize=12)
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Portfolio weights comparison
    x = np.arange(len(returns.columns))
    width = 0.15  # Fixed width for better spacing
    
    for i, (name, weights) in enumerate(portfolio_weights.items()):
        offset = (i - len(portfolio_weights)/2 + 0.5) * width
        axes[1, 1].bar(x + offset, weights, width, label=name, color=colors[i % len(colors)])
    
    axes[1, 1].set_title('Portfolio Weights Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Weight', fontsize=12)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(returns.columns, rotation=45, ha='right')
    axes[1, 1].legend(fontsize=10)
    
    plt.tight_layout()
    
    # Save plot
    filename = f"{title.lower().replace(' ', '_')}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Portfolio comparison plot saved as '{filename}'")


def plot_correlation_matrix(returns: pd.DataFrame) -> None:
    """
    Plot correlation matrix of returns
    """
    correlation_matrix = returns.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5)
    plt.title('Correlation Matrix of Returns')
    plt.tight_layout()
    
    # Save plot instead of showing
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  💾 Correlation matrix saved as 'correlation_matrix.png'") 