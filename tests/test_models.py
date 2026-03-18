"""Tests for the connected vehicle AI system."""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch

from src.models.behavior_classifier import (
    BaselineBehaviorClassifier, EdgeOptimizedClassifier,
    VehicleTelemetryDataset, TensorFlowBaselineModel, RandomForestBaseline
)
from src.models.compression import ModelCompressor, EdgeModelExporter
from src.pipelines.data_pipeline import (
    VehicleSensorSimulator, TelemetryDataGenerator, DataPreprocessor
)
from src.utils.config import get_device_config, DEVICE_CONFIGS
from src.utils.evaluation import ModelEvaluator, PerformanceLeaderboard


class TestBehaviorClassifier:
    """Test cases for behavior classification models."""
    
    def test_baseline_classifier_initialization(self):
        """Test baseline classifier initialization."""
        model = BaselineBehaviorClassifier(input_dim=4, hidden_dims=[32, 16])
        
        assert model.network is not None
        assert len(list(model.parameters())) > 0
    
    def test_edge_optimized_classifier_initialization(self):
        """Test edge-optimized classifier initialization."""
        model = EdgeOptimizedClassifier(input_dim=4, hidden_dim=16)
        
        assert model.input_projection is not None
        assert model.conv1 is not None
        assert model.conv2 is not None
        assert model.classifier is not None
    
    def test_baseline_classifier_forward(self):
        """Test baseline classifier forward pass."""
        model = BaselineBehaviorClassifier(input_dim=4)
        x = torch.randn(1, 4)
        
        output = model(x)
        
        assert output.shape == (1, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)
    
    def test_edge_optimized_classifier_forward(self):
        """Test edge-optimized classifier forward pass."""
        model = EdgeOptimizedClassifier(input_dim=4)
        x = torch.randn(1, 4)
        
        output = model(x)
        
        assert output.shape == (1, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)
    
    def test_vehicle_telemetry_dataset(self):
        """Test vehicle telemetry dataset."""
        features = np.random.randn(100, 4)
        labels = np.random.randint(0, 2, 100)
        
        dataset = VehicleTelemetryDataset(features, labels)
        
        assert len(dataset) == 100
        
        sample_features, sample_label = dataset[0]
        assert sample_features.shape == (4,)
        assert sample_label in [0, 1]


class TestDataPipeline:
    """Test cases for data pipeline components."""
    
    def test_vehicle_sensor_simulator(self):
        """Test vehicle sensor simulator."""
        simulator = VehicleSensorSimulator(
            vehicle_id="TEST001",
            driving_style="normal",
            seed=42
        )
        
        telemetry = simulator.generate_telemetry()
        
        assert telemetry.vehicle_id == "TEST001"
        assert telemetry.speed >= 0
        assert telemetry.acceleration >= -5.0 and telemetry.acceleration <= 5.0
        assert telemetry.brake_pressure >= 0
        assert telemetry.steering_angle >= -45 and telemetry.steering_angle <= 45
    
    def test_telemetry_data_generator(self):
        """Test telemetry data generator."""
        generator = TelemetryDataGenerator(seed=42)
        
        X, y, vehicle_ids = generator.generate_dataset(
            n_samples=100,
            n_vehicles=5,
            aggressive_ratio=0.3
        )
        
        assert X.shape == (100, 4)
        assert y.shape == (100,)
        assert len(vehicle_ids) == 100
        assert np.sum(y == 1) == 30  # 30% aggressive
        assert np.sum(y == 0) == 70  # 70% normal
    
    def test_data_preprocessor(self):
        """Test data preprocessor."""
        preprocessor = DataPreprocessor()
        
        X = np.random.randn(100, 4)
        X_scaled = preprocessor.fit_transform(X)
        
        assert X_scaled.shape == X.shape
        assert np.allclose(np.mean(X_scaled, axis=0), 0, atol=1e-10)
        assert np.allclose(np.std(X_scaled, axis=0), 1, atol=1e-10)
        
        # Test transform on new data
        X_new = np.random.randn(50, 4)
        X_new_scaled = preprocessor.transform(X_new)
        
        assert X_new_scaled.shape == X_new.shape


class TestModelCompression:
    """Test cases for model compression."""
    
    def test_model_compressor_initialization(self):
        """Test model compressor initialization."""
        model = BaselineBehaviorClassifier()
        compressor = ModelCompressor(model, device="cpu")
        
        assert compressor.model == model
        assert compressor.device == "cpu"
    
    def test_magnitude_pruning(self):
        """Test magnitude-based pruning."""
        model = BaselineBehaviorClassifier()
        compressor = ModelCompressor(model, device="cpu")
        
        pruned_model = compressor.prune_magnitude(sparsity=0.3)
        
        assert pruned_model is not None
        assert pruned_model != model  # Should be a different object
    
    def test_dynamic_quantization(self):
        """Test dynamic quantization."""
        model = BaselineBehaviorClassifier()
        compressor = ModelCompressor(model, device="cpu")
        
        quantized_model = compressor.quantize_dynamic_int8()
        
        assert quantized_model is not None
    
    def test_edge_model_exporter(self):
        """Test edge model exporter."""
        model = BaselineBehaviorClassifier()
        exporter = EdgeModelExporter(model, device="cpu")
        
        assert exporter.model == model
        assert exporter.device == "cpu"


class TestConfiguration:
    """Test cases for configuration management."""
    
    def test_device_configs_exist(self):
        """Test that device configurations exist."""
        assert len(DEVICE_CONFIGS) > 0
        
        expected_devices = [
            "raspberry_pi_4", "jetson_nano", "jetson_xavier",
            "android_mobile", "ios_mobile", "mcu_stm32"
        ]
        
        for device in expected_devices:
            assert device in DEVICE_CONFIGS
    
    def test_get_device_config(self):
        """Test getting device configuration."""
        config = get_device_config("raspberry_pi_4")
        
        assert config.name == "Raspberry Pi 4"
        assert config.platform == "raspberry_pi"
        assert config.cpu_cores == 4
        assert config.memory_mb == 4000
    
    def test_get_invalid_device_config(self):
        """Test getting invalid device configuration."""
        with pytest.raises(ValueError):
            get_device_config("invalid_device")


class TestEvaluation:
    """Test cases for evaluation metrics."""
    
    def test_model_evaluator_initialization(self):
        """Test model evaluator initialization."""
        evaluator = ModelEvaluator(device="cpu")
        
        assert evaluator.device == "cpu"
        assert evaluator.results == {}
    
    def test_performance_leaderboard(self):
        """Test performance leaderboard."""
        leaderboard = PerformanceLeaderboard()
        
        leaderboard.add_model_result(
            model_name="test_model",
            accuracy=0.9,
            f1_score=0.85,
            latency_ms=10.0,
            model_size_mb=1.0,
            memory_mb=50.0,
            efficiency_score=0.8
        )
        
        df = leaderboard.get_leaderboard()
        
        assert len(df) == 1
        assert df.iloc[0]["model_name"] == "test_model"
        assert df.iloc[0]["accuracy"] == 0.9


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training pipeline."""
        # Generate data
        generator = TelemetryDataGenerator(seed=42)
        X, y, _ = generator.generate_dataset(n_samples=100, n_vehicles=5)
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X_scaled = preprocessor.fit_transform(X)
        
        # Create dataset
        dataset = VehicleTelemetryDataset(X_scaled, y)
        
        # Create model
        model = BaselineBehaviorClassifier()
        
        # Simple training loop
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCELoss()
        
        model.train()
        for epoch in range(5):  # Short training for test
            optimizer.zero_grad()
            outputs = model(torch.FloatTensor(X_scaled)).squeeze()
            loss = criterion(outputs, torch.FloatTensor(y))
            loss.backward()
            optimizer.step()
        
        # Test inference
        model.eval()
        with torch.no_grad():
            predictions = model(torch.FloatTensor(X_scaled[:10]))
            assert predictions.shape == (10, 1)
            assert torch.all(predictions >= 0) and torch.all(predictions <= 1)
    
    def test_model_compression_pipeline(self):
        """Test model compression pipeline."""
        # Create and train a simple model
        model = BaselineBehaviorClassifier()
        
        # Generate calibration data
        generator = TelemetryDataGenerator(seed=42)
        X_calibration, _, _ = generator.generate_dataset(n_samples=50)
        
        # Apply compression
        compressor = ModelCompressor(model, device="cpu")
        pruned_model = compressor.prune_magnitude(sparsity=0.3)
        quantized_model = compressor.quantize_dynamic_int8()
        
        assert pruned_model is not None
        assert quantized_model is not None


if __name__ == "__main__":
    pytest.main([__file__])
