"""Training script for connected vehicle behavior classification models."""

import argparse
import logging
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
import yaml

from ..models.behavior_classifier import (
    BaselineBehaviorClassifier, EdgeOptimizedClassifier, 
    VehicleTelemetryDataset, TensorFlowBaselineModel, RandomForestBaseline
)
from ..models.compression import ModelCompressor
from ..pipelines.data_pipeline import TelemetryDataGenerator, DataPreprocessor
from ..utils import set_deterministic_seed, setup_logging, get_device, Timer
from ..utils.config import ModelConfig, DataConfig, create_default_config
from ..utils.evaluation import ModelEvaluator, PerformanceLeaderboard

logger = logging.getLogger(__name__)


def generate_data(config: DataConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic telemetry data.
    
    Args:
        config: Data configuration
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger.info("Generating synthetic telemetry data...")
    
    generator = TelemetryDataGenerator(seed=42)
    X, y, vehicle_ids = generator.generate_dataset(
        n_samples=config.n_samples,
        n_vehicles=config.n_vehicles,
        aggressive_ratio=config.aggressive_ratio
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Generated {len(X)} samples: {len(X_train)} train, {len(X_test)} test")
    logger.info(f"Class distribution - Normal: {np.sum(y == 0)}, Aggressive: {np.sum(y == 1)}")
    
    return X_train, X_test, y_train, y_test


def train_pytorch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: ModelConfig,
    device: str
) -> nn.Module:
    """Train PyTorch model.
    
    Args:
        model: PyTorch model
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        config: Model configuration
        device: Device for training
        
    Returns:
        Trained model
    """
    logger.info(f"Training PyTorch model on {device}")
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    
    # Create datasets
    train_dataset = VehicleTelemetryDataset(X_train_scaled, y_train)
    val_dataset = VehicleTelemetryDataset(X_val_scaled, y_val)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False
    )
    
    # Setup training
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.float().to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.float().to(device)
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        logger.info(f"Epoch {epoch+1}/{config.epochs}: "
                   f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= config.early_stopping_patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    return model


def train_tensorflow_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: ModelConfig
) -> TensorFlowBaselineModel:
    """Train TensorFlow model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        config: Model configuration
        
    Returns:
        Trained TensorFlow model
    """
    logger.info("Training TensorFlow model")
    
    tf_model = TensorFlowBaselineModel(input_dim=X_train.shape[1])
    tf_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=config.epochs,
        batch_size=config.batch_size
    )
    
    return tf_model


def train_random_forest_model(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> RandomForestBaseline:
    """Train Random Forest model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained Random Forest model
    """
    logger.info("Training Random Forest model")
    
    rf_model = RandomForestBaseline()
    rf_model.train(X_train, y_train)
    
    return rf_model


def compress_model(model: nn.Module, X_calibration: np.ndarray, device: str) -> Dict[str, nn.Module]:
    """Apply compression techniques to the model.
    
    Args:
        model: Original model
        X_calibration: Calibration data for quantization
        device: Device for compression
        
    Returns:
        Dictionary of compressed models
    """
    logger.info("Applying model compression techniques")
    
    compressor = ModelCompressor(model, device)
    compressed_models = {}
    
    # Magnitude pruning
    pruned_model = compressor.prune_magnitude(sparsity=0.3)
    compressed_models["pruned"] = pruned_model
    
    # Dynamic quantization
    quantized_model = compressor.quantize_dynamic_int8()
    compressed_models["quantized_dynamic"] = quantized_model
    
    # Static quantization (if calibration data available)
    if len(X_calibration) > 0:
        X_calibration_tensor = torch.FloatTensor(X_calibration).to(device)
        static_quantized = compressor.quantize_static_int8(X_calibration_tensor)
        compressed_models["quantized_static"] = static_quantized
    
    return compressed_models


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train connected vehicle behavior models")
    parser.add_argument("--config", type=str, default="configs/training.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output_dir", type=str, default="models",
                       help="Output directory for trained models")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device for training (auto, cpu, cuda)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    # Setup
    set_deterministic_seed(args.seed)
    setup_logging()
    
    device = get_device() if args.device == "auto" else args.device
    logger.info(f"Using device: {device}")
    
    # Load configuration
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        logger.info("Using default configuration")
        config = create_default_config()
    
    model_config = ModelConfig(**config.get("model", {}))
    data_config = DataConfig(**config.get("data", {}))
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate data
    with Timer("Data Generation"):
        X_train, X_test, y_train, y_test = generate_data(data_config)
    
    # Split training data for validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=model_config.validation_split, 
        random_state=42, stratify=y_train
    )
    
    # Initialize evaluator and leaderboard
    evaluator = ModelEvaluator(device)
    leaderboard = PerformanceLeaderboard()
    
    # Train PyTorch models
    logger.info("Training PyTorch baseline model...")
    with Timer("PyTorch Baseline Training"):
        baseline_model = BaselineBehaviorClassifier(
            input_dim=X_train.shape[1],
            hidden_dims=model_config.hidden_dims
        )
        baseline_model = train_pytorch_model(
            baseline_model, X_train_split, y_train_split,
            X_val_split, y_val_split, model_config, device
        )
    
    logger.info("Training PyTorch edge-optimized model...")
    with Timer("PyTorch Edge Training"):
        edge_model = EdgeOptimizedClassifier(
            input_dim=X_train.shape[1],
            hidden_dim=16
        )
        edge_model = train_pytorch_model(
            edge_model, X_train_split, y_train_split,
            X_val_split, y_val_split, model_config, device
        )
    
    # Train TensorFlow model
    logger.info("Training TensorFlow model...")
    with Timer("TensorFlow Training"):
        tf_model = train_tensorflow_model(
            X_train_split, y_train_split,
            X_val_split, y_val_split, model_config
        )
    
    # Train Random Forest model
    logger.info("Training Random Forest model...")
    with Timer("Random Forest Training"):
        rf_model = train_random_forest_model(X_train_split, y_train_split)
    
    # Apply compression to PyTorch models
    logger.info("Applying model compression...")
    with Timer("Model Compression"):
        compressed_baseline = compress_model(baseline_model, X_train_split[:100], device)
        compressed_edge = compress_model(edge_model, X_train_split[:100], device)
    
    # Evaluate all models
    logger.info("Evaluating models...")
    models_to_evaluate = {
        "baseline_pytorch": baseline_model,
        "edge_optimized_pytorch": edge_model,
        **{f"baseline_{k}": v for k, v in compressed_baseline.items()},
        **{f"edge_{k}": v for k, v in compressed_edge.items()}
    }
    
    input_shape = (X_test.shape[1],)
    
    for model_name, model in models_to_evaluate.items():
        logger.info(f"Evaluating {model_name}...")
        
        # Accuracy evaluation
        accuracy_metrics = evaluator.evaluate_accuracy(model, X_test, y_test)
        
        # Efficiency evaluation
        efficiency_metrics = evaluator.evaluate_efficiency(model, input_shape)
        
        # Add to leaderboard
        leaderboard.add_model_result(
            model_name=model_name,
            accuracy=accuracy_metrics["accuracy"],
            f1_score=accuracy_metrics["f1_score"],
            latency_ms=efficiency_metrics["mean_latency_ms"],
            model_size_mb=efficiency_metrics["model_size_mb"],
            memory_mb=efficiency_metrics.get("peak_memory_mb", 0),
            efficiency_score=efficiency_metrics["efficiency_score"]
        )
    
    # Evaluate TensorFlow and Random Forest models
    logger.info("Evaluating TensorFlow model...")
    tf_predictions = tf_model.predict(X_test)
    tf_pred_binary = (tf_predictions > 0.5).astype(int)
    
    from sklearn.metrics import accuracy_score, f1_score
    tf_accuracy = accuracy_score(y_test, tf_pred_binary)
    tf_f1 = f1_score(y_test, tf_pred_binary)
    
    leaderboard.add_model_result(
        model_name="tensorflow_baseline",
        accuracy=tf_accuracy,
        f1_score=tf_f1,
        latency_ms=0,  # Would need TensorFlow-specific benchmarking
        model_size_mb=0,  # Would need TensorFlow-specific size calculation
        memory_mb=0,
        efficiency_score=0
    )
    
    logger.info("Evaluating Random Forest model...")
    rf_predictions = rf_model.predict(X_test)
    rf_pred_binary = (rf_predictions > 0.5).astype(int)
    
    rf_accuracy = accuracy_score(y_test, rf_pred_binary)
    rf_f1 = f1_score(y_test, rf_pred_binary)
    
    leaderboard.add_model_result(
        model_name="random_forest_baseline",
        accuracy=rf_accuracy,
        f1_score=rf_f1,
        latency_ms=0,  # Would need scikit-learn-specific benchmarking
        model_size_mb=0,  # Would need scikit-learn-specific size calculation
        memory_mb=0,
        efficiency_score=0
    )
    
    # Print results
    leaderboard.print_leaderboard()
    
    # Save models
    logger.info("Saving trained models...")
    torch.save(baseline_model.state_dict(), f"{args.output_dir}/baseline_model.pth")
    torch.save(edge_model.state_dict(), f"{args.output_dir}/edge_model.pth")
    
    # Save results
    results_df = leaderboard.get_leaderboard()
    results_df.to_csv(f"{args.output_dir}/training_results.csv", index=False)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
