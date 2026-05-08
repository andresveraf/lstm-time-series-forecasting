"""
LSTM Model Training Script
Handles model training with early stopping, learning rate scheduling, and checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from typing import Dict, Optional, Tuple
import time
from datetime import datetime

from .lstm_model import LSTMModelWrapper, create_model_from_config
from ..features import FeatureBuilder


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        """
        Check if should stop training
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


class LSTMTrainer:
    """
    Trainer class for LSTM time series forecasting model
    """
    
    def __init__(
        self,
        model: LSTMModelWrapper,
        config: Dict,
        device: str = None
    ):
        """
        Initialize trainer
        
        Args:
            model: LSTMModelWrapper instance
            config: Configuration dictionary
            device: Device to use for training
        """
        self.model = model
        self.config = config
        self.training_config = config.get('training', {})
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Initialize loss function
        loss_type = self.training_config.get('loss', 'MSELoss')
        if loss_type == 'MSELoss':
            self.criterion = nn.MSELoss()
        elif loss_type == 'HuberLoss':
            self.criterion = nn.HuberLoss()
        elif loss_type == 'L1Loss':
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        # Initialize optimizer
        optimizer_type = self.training_config.get('optimizer', 'Adam')
        learning_rate = self.training_config.get('learning_rate', 0.001)
        weight_decay = self.training_config.get('weight_decay', 1e-5)
        
        if optimizer_type == 'Adam':
            self.optimizer = optim.Adam(
                self.model.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'AdamW':
            self.optimizer = optim.AdamW(
                self.model.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'SGD':
            self.optimizer = optim.SGD(
                self.model.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        # Initialize scheduler
        scheduler_config = self.training_config.get('scheduler', {})
        if scheduler_config.get('type') == 'ReduceLROnPlateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=scheduler_config.get('factor', 0.5),
                patience=scheduler_config.get('patience', 10),
                min_lr=scheduler_config.get('min_lr', 1e-6)
            )
        else:
            self.scheduler = None
        
        # Initialize early stopping
        early_stopping_config = self.training_config.get('early_stopping', {})
        self.early_stopping = EarlyStopping(
            patience=early_stopping_config.get('patience', 15),
            min_delta=early_stopping_config.get('min_delta', 1e-4)
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        self.best_model_state = None
        
    def train_epoch(
        self,
        train_loader: DataLoader
    ) -> float:
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average training loss
        """
        self.model.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch_X, batch_y in train_loader:
            # Move to device
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model.model(batch_X)
            loss = self.criterion(predictions, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.model.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> float:
        """
        Validate model
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average validation loss
        """
        self.model.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                # Move to device
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Forward pass
                predictions = self.model.model(batch_X)
                loss = self.criterion(predictions, batch_y)
                
                total_loss += loss.item()
                n_batches += 1
        
        return total_loss / n_batches
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        save_dir: Optional[str] = None
    ) -> Dict:
        """
        Complete training loop
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            save_dir: Directory to save checkpoints
        
        Returns:
            Training history dictionary
        """
        print("\n" + "="*60)
        print("Starting LSTM Training")
        print("="*60)
        
        # Create data loaders
        batch_size = self.training_config.get('batch_size', 16)
        
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.FloatTensor(y_val)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        num_epochs = self.training_config.get('num_epochs', 200)
        
        print(f"\nTraining configuration:")
        print(f"  - Epochs: {num_epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Learning rate: {self.training_config.get('learning_rate', 0.001)}")
        print(f"  - Optimizer: {self.training_config.get('optimizer', 'Adam')}")
        print(f"  - Loss function: {self.training_config.get('loss', 'MSELoss')}")
        print(f"  - Early stopping patience: {self.early_stopping.patience}")
        
        print(f"\nData:")
        print(f"  - Training samples: {len(X_train)}")
        print(f"  - Validation samples: {len(X_val)}")
        print(f"  - Input shape: {X_train.shape}")
        print(f"  - Output shape: {y_train.shape}")
        
        # Training loop
        start_time = time.time()
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss = self.validate(val_loader)
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.best_model_state = {
                    'epoch': epoch,
                    'model_state_dict': self.model.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss
                }
            
            # Print progress
            epoch_time = time.time() - epoch_start
            print(f"Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.2f}s - "
                  f"Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f} - "
                  f"LR: {current_lr:.6f}")
            
            # Check early stopping
            if self.early_stopping(val_loss):
                print(f"\n✓ Early stopping triggered at epoch {epoch+1}")
                break
        
        total_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60)
        print(f"  - Total time: {total_time:.2f}s ({total_time/60:.2f}min)")
        print(f"  - Best validation loss: {best_val_loss:.6f}")
        print(f"  - Final training loss: {train_loss:.6f}")
        
        # Load best model
        if self.best_model_state is not None:
            self.model.model.load_state_dict(self.best_model_state['model_state_dict'])
            print(f"  - Best model loaded from epoch {self.best_model_state['epoch']+1}")
        
        # Save model
        if save_dir is not None:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            
            # Save best model
            best_model_path = save_path / self.config.get('model', {}).get('best_model_name', 'best_lstm_model.pt')
            self.model.save_model(str(best_model_path))
            
            # Save training history
            history_path = save_path / 'training_history.csv'
            history_df = pd.DataFrame(self.history)
            history_df.to_csv(history_path, index=False)
            
            print(f"  - Model saved: {best_model_path}")
            print(f"  - Training history saved: {history_path}")
        
        return self.history


def main():
    """Main training execution"""
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    # Load configuration
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("LSTM Model Training")
    print("="*60)
    
    # Load data
    data_dir = Path(__file__).parent.parent.parent / "data" / "processed"
    
    print("\nLoading data...")
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    
    # Feature engineering
    print("\nBuilding features...")
    feature_builder = FeatureBuilder(config)
    features = feature_builder.build_features(train_df, val_df=val_df)
    
    # Create model
    print("\nCreating model...")
    input_size = features['X_train'].shape[2]
    model_wrapper = create_model_from_config(config, input_size)
    
    # Create trainer
    trainer = LSTMTrainer(model_wrapper, config)
    
    # Train model
    save_dir = Path(__file__).parent.parent.parent / "models"
    history = trainer.train(
        X_train=features['X_train'],
        y_train=features['y_train'],
        X_val=features['X_val'],
        y_val=features['y_val'],
        save_dir=str(save_dir)
    )
    
    # Save scaler
    scaler_path = save_dir / "scaler.pkl"
    feature_builder.save_scaler(str(scaler_path))
    
    print("\n✓ Training pipeline complete!")


if __name__ == "__main__":
    main()