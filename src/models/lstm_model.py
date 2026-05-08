"""
LSTM Time Series Forecasting Model
Implements a stacked LSTM with optional attention mechanism for multi-step forecasting.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class LSTMForecastModel(nn.Module):
    """
    Stacked LSTM model for time series forecasting
    
    Architecture:
    - Stacked LSTM layers (2 layers by default)
    - Dropout for regularization
    - Fully connected output layer for direct multi-step forecasting
    - Optional attention mechanism
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        dropout: float = 0.2,
        bidirectional: bool = False,
        attention: bool = False
    ):
        """
        Initialize LSTM Forecast Model
        
        Args:
            input_size: Number of input features
            hidden_size: Number of LSTM hidden units
            num_layers: Number of stacked LSTM layers
            output_size: Forecast horizon (number of time steps to predict)
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
            attention: Add attention mechanism
        """
        super(LSTMForecastModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.bidirectional = bidirectional
        self.attention = attention
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        # Attention layer (optional)
        if attention:
            self.attention_layer = nn.Sequential(
                nn.Linear(lstm_output_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1)
            )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Output layer (direct multi-step forecasting)
        self.fc = nn.Linear(lstm_output_size, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)
        
        Returns:
            Predictions of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use attention or take last hidden state
        if self.attention:
            # Attention mechanism
            attention_weights = self.attention_layer(lstm_out)  # (batch, seq, 1)
            attention_weights = torch.softmax(attention_weights, dim=1)
            
            # Apply attention weights
            context = torch.sum(lstm_out * attention_weights, dim=1)  # (batch, hidden)
            output = self.dropout(context)
        else:
            # Use last hidden state
            if self.bidirectional:
                # Concatenate forward and backward final states
                h_forward = h_n[-2]  # Last forward layer
                h_backward = h_n[-1]  # Last backward layer
                last_hidden = torch.cat([h_forward, h_backward], dim=1)
            else:
                last_hidden = h_n[-1]  # Last layer
            
            output = self.dropout(last_hidden)
        
        # Output layer
        predictions = self.fc(output)
        
        return predictions
    
    def get_attention_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get attention weights for interpretability
        
        Args:
            x: Input tensor
        
        Returns:
            Tuple of (predictions, attention_weights)
        """
        if not self.attention:
            raise ValueError("Attention mechanism not enabled")
        
        lstm_out, _ = self.lstm(x)
        attention_weights = self.attention_layer(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Apply attention
        context = torch.sum(lstm_out * attention_weights, dim=1)
        output = self.dropout(context)
        predictions = self.fc(output)
        
        return predictions, attention_weights.squeeze(-1)
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        n_samples: int = 100,
        confidence_level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions with confidence intervals using Monte Carlo Dropout
        
        Args:
            x: Input tensor
            n_samples: Number of Monte Carlo samples
            confidence_level: Confidence interval level (e.g., 0.95 for 95% CI)
        
        Returns:
            Tuple of (mean_predictions, lower_bound, upper_bound)
        """
        self.eval()
        
        # Enable dropout during inference
        self.train()
        
        predictions_list = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self(x)
                predictions_list.append(pred.cpu().numpy())
        
        # Stack predictions
        predictions_array = np.stack(predictions_list, axis=0)  # (n_samples, batch, output)
        
        # Calculate statistics
        mean_pred = np.mean(predictions_array, axis=0)
        std_pred = np.std(predictions_array, axis=0)
        
        # Calculate confidence intervals
        z_score = 1.96  # For 95% confidence
        lower_bound = mean_pred - z_score * std_pred
        upper_bound = mean_pred + z_score * std_pred
        
        return mean_pred, lower_bound, upper_bound


class LSTMModelWrapper:
    """
    Wrapper class for LSTM model with training and inference methods
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 6,
        dropout: float = 0.2,
        bidirectional: bool = False,
        attention: bool = False,
        device: str = None
    ):
        """
        Initialize LSTM Model Wrapper
        
        Args:
            input_size: Number of input features
            hidden_size: Number of LSTM hidden units
            num_layers: Number of LSTM layers
            output_size: Forecast horizon
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
            attention: Add attention mechanism
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.attention = attention
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Initialize model
        self.model = LSTMForecastModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_size=output_size,
            dropout=dropout,
            bidirectional=bidirectional,
            attention=attention
        ).to(self.device)
        
        print(f"✓ LSTM Model initialized on {self.device}")
        print(f"  - Input size: {input_size}")
        print(f"  - Hidden size: {hidden_size}")
        print(f"  - Layers: {num_layers}")
        print(f"  - Output size: {output_size}")
        print(f"  - Bidirectional: {bidirectional}")
        print(f"  - Attention: {attention}")
        
        # Count parameters
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"  - Total parameters: {n_params:,}")
    
    def save_model(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'output_size': self.output_size,
            'dropout': self.dropout,
            'bidirectional': self.bidirectional,
            'attention': self.attention
        }
        
        torch.save(checkpoint, path)
        print(f"✓ Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from {path}")


def create_model_from_config(config: dict, input_size: int, device: str = None) -> LSTMModelWrapper:
    """
    Create LSTM model from configuration dictionary
    
    Args:
        config: Configuration dictionary
        input_size: Number of input features
        device: Device to use
    
    Returns:
        LSTMModelWrapper instance
    """
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    
    return LSTMModelWrapper(
        input_size=input_size,
        hidden_size=model_config.get('hidden_size', 128),
        num_layers=model_config.get('num_layers', 2),
        output_size=model_config.get('output_size', 6),
        dropout=model_config.get('dropout', 0.2),
        bidirectional=model_config.get('bidirectional', False),
        attention=model_config.get('attention', False),
        device=device
    )


if __name__ == "__main__":
    # Test model creation
    print("Testing LSTM Model")
    print("="*60)
    
    # Create dummy data
    batch_size = 16
    seq_length = 12
    input_size = 20
    output_size = 6
    
    x = torch.randn(batch_size, seq_length, input_size)
    
    # Create model
    model_wrapper = LSTMModelWrapper(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        output_size=output_size,
        dropout=0.2,
        attention=True
    )
    
    # Forward pass
    model_wrapper.model.eval()
    with torch.no_grad():
        predictions = model_wrapper.model(x)
    
    print(f"\n✓ Forward pass successful")
    print(f"  - Input shape: {x.shape}")
    print(f"  - Output shape: {predictions.shape}")
    
    # Test uncertainty prediction
    mean, lower, upper = model_wrapper.model.predict_with_uncertainty(x, n_samples=10)
    print(f"\n✓ Uncertainty prediction successful")
    print(f"  - Mean shape: {mean.shape}")
    print(f"  - Lower bound shape: {lower.shape}")
    print(f"  - Upper bound shape: {upper.shape}")