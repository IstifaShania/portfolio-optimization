"""
DSL Model - Simplified Deep Supervised Learning Model for Portfolio Optimization
Based on DSLwDE repository: https://github.com/DSLwDE/DSLwDE.git
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class DSLModel(nn.Module):
    """
    Deep Supervised Learning Model for Portfolio Optimization
    Simplified version of the DSLwDE model
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 output_dim: int = None):
        """
        Initialize DSL Model
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            output_dim: Output dimension (1 for portfolio weights)
        """
        super(DSLModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layers with batch normalization
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn1 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 4)
        self.fc3 = nn.Linear(hidden_dim // 4, output_dim if output_dim else 1)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, input_dim) or (batch_size, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # Handle both 2D and 3D input
        if len(x.shape) == 2:
            # 2D input: (batch_size, input_dim) - treat as single timestep
            batch_size, input_dim = x.shape
            x = x.unsqueeze(1)  # Add sequence dimension: (batch_size, 1, input_dim)
            seq_len = 1
        else:
            # 3D input: (batch_size, seq_len, input_dim)
            batch_size, seq_len, _ = x.shape
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, hidden_dim)
        
        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.layer_norm(attn_out + lstm_out)  # Residual connection
        
        # Global average pooling
        pooled = torch.mean(attn_out, dim=1)  # (batch_size, hidden_dim)
        
        # Output layers with batch normalization
        out = self.fc1(pooled)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc3(out)
        
        return out


class DSLEnsemble(nn.Module):
    """
    Ensemble of DSL Models for robust predictions
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 num_models: int = 5,
                 dropout: float = 0.2):
        """
        Initialize DSL Ensemble
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of LSTM layers
            num_models: Number of models in ensemble
            dropout: Dropout rate
        """
        super(DSLEnsemble, self).__init__()
        
        self.num_models = num_models
        self.models = nn.ModuleList([
            DSLModel(input_dim, hidden_dim, num_layers, dropout)
            for _ in range(num_models)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ensemble
        
        Args:
            x: Input tensor
            
        Returns:
            Ensemble prediction
        """
        predictions = []
        for model in self.models:
            pred = model(x)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = torch.stack(predictions, dim=0).mean(dim=0)
        return ensemble_pred
    
    def get_uncertainty(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get prediction and uncertainty from ensemble
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (prediction, uncertainty)
        """
        predictions = []
        for model in self.models:
            pred = model(x)
            predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)  # (num_models, batch_size, output_dim)
        
        # Mean prediction
        mean_pred = predictions.mean(dim=0)
        
        # Uncertainty (standard deviation)
        uncertainty = predictions.std(dim=0)
        
        return mean_pred, uncertainty


def create_dsl_model(input_dim: int, 
                    model_type: str = "single",
                    **kwargs) -> nn.Module:
    """
    Factory function to create DSL model
    
    Args:
        input_dim: Input feature dimension
        model_type: Type of model ("single" or "ensemble")
        **kwargs: Additional arguments for model initialization
        
    Returns:
        DSL model instance
    """
    if model_type == "single":
        return DSLModel(input_dim, **kwargs)
    elif model_type == "ensemble":
        return DSLEnsemble(input_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}") 