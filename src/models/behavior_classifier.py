"""Core models for connected vehicle driving behavior analysis."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from ..utils.seeding import set_deterministic_seed

logger = logging.getLogger(__name__)


class VehicleTelemetryDataset(Dataset):
    """PyTorch dataset for vehicle telemetry data.
    
    Args:
        features: Array of shape (n_samples, n_features) containing telemetry data
        labels: Array of shape (n_samples,) containing behavior labels
        scaler: Optional fitted StandardScaler for normalization
    """
    
    def __init__(
        self, 
        features: np.ndarray, 
        labels: np.ndarray,
        scaler: Optional[StandardScaler] = None
    ) -> None:
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.scaler = scaler
        
        if scaler is not None:
            self.features = torch.FloatTensor(scaler.transform(features))
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class BaselineBehaviorClassifier(nn.Module):
    """Baseline neural network for driving behavior classification.
    
    A simple multi-layer perceptron for binary classification of aggressive
    vs normal driving behavior based on vehicle telemetry data.
    """
    
    def __init__(self, input_dim: int = 4, hidden_dims: List[int] = [32, 16]) -> None:
        """Initialize the baseline classifier.
        
        Args:
            input_dim: Number of input features (speed, acceleration, brake, steering)
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, 1) with sigmoid activation
        """
        return torch.sigmoid(self.network(x))


class EdgeOptimizedClassifier(nn.Module):
    """Edge-optimized classifier with reduced parameters and quantization support.
    
    Uses depthwise separable convolutions and reduced precision for edge deployment.
    """
    
    def __init__(self, input_dim: int = 4, hidden_dim: int = 16) -> None:
        """Initialize the edge-optimized classifier.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden layer dimension (reduced for edge deployment)
        """
        super().__init__()
        
        # Reshape input for 1D convolution
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Lightweight 1D convolution layers
        self.conv1 = nn.Conv1d(1, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(4, 8, kernel_size=3, padding=1)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the edge-optimized network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, 1) with sigmoid activation
        """
        # Project to hidden dimension
        x = self.input_projection(x)  # (batch_size, hidden_dim)
        
        # Reshape for 1D convolution
        x = x.unsqueeze(1)  # (batch_size, 1, hidden_dim)
        
        # Apply convolutions
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # Global pooling
        x = self.global_pool(x).squeeze(-1)  # (batch_size, 8)
        
        # Classification
        x = self.classifier(x)
        
        return torch.sigmoid(x)


class TensorFlowBaselineModel:
    """TensorFlow implementation of baseline model for comparison."""
    
    def __init__(self, input_dim: int = 4) -> None:
        """Initialize TensorFlow model.
        
        Args:
            input_dim: Number of input features
        """
        self.input_dim = input_dim
        self.model = None
        self.scaler = StandardScaler()
        
    def build_model(self) -> tf.keras.Model:
        """Build the TensorFlow model architecture."""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.input_dim,)),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32
    ) -> tf.keras.Model:
        """Train the TensorFlow model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Trained model
        """
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Build and train model
        self.model = self.build_model()
        
        callbacks = []
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            )
        
        self.model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0
        )
        
        return self.model
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data.
        
        Args:
            X: Input features
            
        Returns:
            Predicted probabilities
        """
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled, verbose=0)


class RandomForestBaseline:
    """Random Forest baseline for comparison with neural networks."""
    
    def __init__(self, n_estimators: int = 100, random_state: int = 42) -> None:
        """Initialize Random Forest classifier.
        
        Args:
            n_estimators: Number of trees in the forest
            random_state: Random state for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=10,
            min_samples_split=5
        )
        self.scaler = StandardScaler()
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data.
        
        Args:
            X: Input features
            
        Returns:
            Predicted probabilities
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a PyTorch model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb
