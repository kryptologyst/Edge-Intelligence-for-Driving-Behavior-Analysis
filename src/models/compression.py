"""Model compression and optimization utilities for edge deployment."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.quantization import quantize_dynamic, quantize_static
import onnx
import onnxruntime as ort
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ModelCompressor:
    """Utility class for model compression techniques."""
    
    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        """Initialize the model compressor.
        
        Args:
            model: PyTorch model to compress
            device: Device to run compression on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
    def prune_magnitude(
        self, 
        sparsity: float = 0.3,
        importance_threshold: Optional[float] = None
    ) -> nn.Module:
        """Apply magnitude-based pruning to the model.
        
        Args:
            sparsity: Target sparsity ratio (0.0 to 1.0)
            importance_threshold: Optional threshold for pruning
            
        Returns:
            Pruned model
        """
        pruned_model = self.model
        
        for name, module in pruned_model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                # Calculate magnitude-based importance
                weights = module.weight.data
                importance = torch.abs(weights)
                
                if importance_threshold is None:
                    # Calculate threshold based on sparsity
                    flat_importance = importance.flatten()
                    threshold = torch.quantile(flat_importance, sparsity)
                else:
                    threshold = importance_threshold
                
                # Create mask
                mask = importance > threshold
                module.weight.data *= mask.float()
                
                logger.info(f"Pruned {name}: {mask.sum().item()}/{mask.numel()} weights kept")
        
        return pruned_model
    
    def quantize_dynamic_int8(self) -> nn.Module:
        """Apply dynamic quantization to INT8.
        
        Returns:
            Quantized model
        """
        quantized_model = quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv1d},
            dtype=torch.qint8
        )
        
        logger.info("Applied dynamic quantization to INT8")
        return quantized_model
    
    def quantize_static_int8(
        self, 
        calibration_data: torch.Tensor,
        num_calibration_batches: int = 10
    ) -> nn.Module:
        """Apply static quantization to INT8 with calibration.
        
        Args:
            calibration_data: Data for calibration
            num_calibration_batches: Number of batches for calibration
            
        Returns:
            Quantized model
        """
        # Prepare model for quantization
        self.model.eval()
        self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        # Prepare the model
        prepared_model = torch.quantization.prepare(self.model)
        
        # Calibrate with sample data
        batch_size = len(calibration_data) // num_calibration_batches
        for i in range(num_calibration_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(calibration_data))
            batch = calibration_data[start_idx:end_idx]
            
            with torch.no_grad():
                prepared_model(batch)
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(prepared_model)
        
        logger.info("Applied static quantization to INT8")
        return quantized_model


class EdgeModelExporter:
    """Export models to various edge deployment formats."""
    
    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        """Initialize the exporter.
        
        Args:
            model: PyTorch model to export
            device: Device to run export on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
    def export_to_onnx(
        self, 
        input_shape: Tuple[int, ...],
        output_path: str,
        opset_version: int = 11
    ) -> str:
        """Export model to ONNX format.
        
        Args:
            input_shape: Input tensor shape (excluding batch dimension)
            output_path: Path to save ONNX model
            opset_version: ONNX opset version
            
        Returns:
            Path to exported ONNX model
        """
        # Create dummy input
        dummy_input = torch.randn(1, *input_shape).to(self.device)
        
        # Export to ONNX
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        logger.info(f"Model exported to ONNX: {output_path}")
        return output_path
    
    def export_to_tflite(
        self, 
        input_shape: Tuple[int, ...],
        output_path: str
    ) -> str:
        """Export model to TensorFlow Lite format.
        
        Args:
            input_shape: Input tensor shape
            output_path: Path to save TFLite model
            
        Returns:
            Path to exported TFLite model
        """
        # First export to ONNX
        onnx_path = output_path.replace('.tflite', '.onnx')
        self.export_to_onnx(input_shape, onnx_path)
        
        # Convert ONNX to TFLite (simplified - in practice, use tf2onnx)
        logger.info(f"ONNX to TFLite conversion would be implemented here: {output_path}")
        return output_path
    
    def export_to_coreml(
        self, 
        input_shape: Tuple[int, ...],
        output_path: str
    ) -> str:
        """Export model to CoreML format.
        
        Args:
            input_shape: Input tensor shape
            output_path: Path to save CoreML model
            
        Returns:
            Path to exported CoreML model
        """
        # First export to ONNX
        onnx_path = output_path.replace('.mlmodel', '.onnx')
        self.export_to_onnx(input_shape, onnx_path)
        
        # Convert ONNX to CoreML (simplified - in practice, use onnx-coreml)
        logger.info(f"ONNX to CoreML conversion would be implemented here: {output_path}")
        return output_path


class EdgeRuntime:
    """Runtime for edge model inference."""
    
    def __init__(self, model_path: str, runtime_type: str = "onnx") -> None:
        """Initialize edge runtime.
        
        Args:
            model_path: Path to the model file
            runtime_type: Type of runtime ('onnx', 'tflite', 'coreml')
        """
        self.model_path = model_path
        self.runtime_type = runtime_type
        self.session = None
        
        if runtime_type == "onnx":
            self._load_onnx_model()
        else:
            logger.warning(f"Runtime type {runtime_type} not implemented yet")
    
    def _load_onnx_model(self) -> None:
        """Load ONNX model."""
        try:
            self.session = ort.InferenceSession(self.model_path)
            logger.info(f"ONNX model loaded: {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Run inference on input data.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        if self.session is None:
            raise ValueError("Model not loaded")
        
        if self.runtime_type == "onnx":
            input_name = self.session.get_inputs()[0].name
            output_name = self.session.get_outputs()[0].name
            
            result = self.session.run([output_name], {input_name: input_data})
            return result[0]
        else:
            raise NotImplementedError(f"Runtime type {self.runtime_type} not implemented")


class ModelBenchmark:
    """Benchmark model performance on edge devices."""
    
    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        """Initialize benchmark.
        
        Args:
            model: Model to benchmark
            device: Device to run benchmark on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
    def benchmark_latency(
        self, 
        input_shape: Tuple[int, ...],
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict[str, float]:
        """Benchmark model inference latency.
        
        Args:
            input_shape: Input tensor shape
            num_runs: Number of benchmark runs
            warmup_runs: Number of warmup runs
            
        Returns:
            Dictionary with latency statistics
        """
        # Create dummy input
        dummy_input = torch.randn(1, *input_shape).to(self.device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self.model(dummy_input)
        
        # Benchmark runs
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
                end_time = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
                
                if self.device == "cuda":
                    start_time.record()
                    _ = self.model(dummy_input)
                    end_time.record()
                    torch.cuda.synchronize()
                    times.append(start_time.elapsed_time(end_time) / 1000.0)  # Convert to seconds
                else:
                    import time
                    start = time.time()
                    _ = self.model(dummy_input)
                    end = time.time()
                    times.append(end - start)
        
        # Calculate statistics
        times = np.array(times)
        stats = {
            "mean_latency_ms": np.mean(times) * 1000,
            "std_latency_ms": np.std(times) * 1000,
            "p50_latency_ms": np.percentile(times, 50) * 1000,
            "p95_latency_ms": np.percentile(times, 95) * 1000,
            "p99_latency_ms": np.percentile(times, 99) * 1000,
            "min_latency_ms": np.min(times) * 1000,
            "max_latency_ms": np.max(times) * 1000,
        }
        
        return stats
    
    def benchmark_memory_usage(self, input_shape: Tuple[int, ...]) -> Dict[str, float]:
        """Benchmark model memory usage.
        
        Args:
            input_shape: Input tensor shape
            
        Returns:
            Dictionary with memory statistics
        """
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            dummy_input = torch.randn(1, *input_shape).to(self.device)
            
            with torch.no_grad():
                _ = self.model(dummy_input)
            
            memory_stats = {
                "peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
                "current_memory_mb": torch.cuda.memory_allocated() / 1024**2,
            }
            
            torch.cuda.empty_cache()
            return memory_stats
        else:
            # For CPU, we can only estimate model size
            import psutil
            process = psutil.Process()
            memory_before = process.memory_info().rss / 1024**2
            
            dummy_input = torch.randn(1, *input_shape)
            with torch.no_grad():
                _ = self.model(dummy_input)
            
            memory_after = process.memory_info().rss / 1024**2
            
            return {
                "memory_increase_mb": memory_after - memory_before,
                "current_memory_mb": memory_after,
            }
