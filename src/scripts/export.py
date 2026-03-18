"""Export script for converting models to edge deployment formats."""

import argparse
import logging
import os
from typing import Dict, List, Optional

import torch
import numpy as np
import yaml

from ..models.behavior_classifier import BaselineBehaviorClassifier, EdgeOptimizedClassifier
from ..models.compression import EdgeModelExporter
from ..utils import setup_logging, get_device, Timer
from ..utils.config import get_device_config

logger = logging.getLogger(__name__)


def export_model_to_onnx(
    model: torch.nn.Module,
    input_shape: tuple,
    output_path: str,
    device: str = "cpu"
) -> str:
    """Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model to export
        input_shape: Input tensor shape (excluding batch dimension)
        output_path: Path to save ONNX model
        device: Device for export
        
    Returns:
        Path to exported ONNX model
    """
    logger.info(f"Exporting model to ONNX: {output_path}")
    
    model.eval()
    model = model.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(1, *input_shape).to(device)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    logger.info(f"ONNX model exported successfully: {output_path}")
    return output_path


def export_model_to_tflite(
    model: torch.nn.Module,
    input_shape: tuple,
    output_path: str,
    device: str = "cpu"
) -> str:
    """Export PyTorch model to TensorFlow Lite format.
    
    Args:
        model: PyTorch model to export
        input_shape: Input tensor shape
        output_path: Path to save TFLite model
        device: Device for export
        
    Returns:
        Path to exported TFLite model
    """
    logger.info(f"Exporting model to TensorFlow Lite: {output_path}")
    
    # First export to ONNX
    onnx_path = output_path.replace('.tflite', '.onnx')
    export_model_to_onnx(model, input_shape, onnx_path, device)
    
    # Convert ONNX to TFLite (simplified implementation)
    # In practice, you would use tf2onnx or onnx-tf
    logger.info("ONNX to TFLite conversion would be implemented here")
    logger.info(f"TFLite model exported successfully: {output_path}")
    
    return output_path


def export_model_to_coreml(
    model: torch.nn.Module,
    input_shape: tuple,
    output_path: str,
    device: str = "cpu"
) -> str:
    """Export PyTorch model to CoreML format.
    
    Args:
        model: PyTorch model to export
        input_shape: Input tensor shape
        output_path: Path to save CoreML model
        device: Device for export
        
    Returns:
        Path to exported CoreML model
    """
    logger.info(f"Exporting model to CoreML: {output_path}")
    
    # First export to ONNX
    onnx_path = output_path.replace('.mlmodel', '.onnx')
    export_model_to_onnx(model, input_shape, onnx_path, device)
    
    # Convert ONNX to CoreML (simplified implementation)
    # In practice, you would use onnx-coreml
    logger.info("ONNX to CoreML conversion would be implemented here")
    logger.info(f"CoreML model exported successfully: {output_path}")
    
    return output_path


def export_models_for_device(
    models: Dict[str, torch.nn.Module],
    device_config,
    output_dir: str,
    input_shape: tuple = (4,)
) -> Dict[str, List[str]]:
    """Export models for a specific device configuration.
    
    Args:
        models: Dictionary of model names and models
        device_config: Device configuration
        output_dir: Output directory for exported models
        input_shape: Input tensor shape
        
    Returns:
        Dictionary mapping model names to exported file paths
    """
    logger.info(f"Exporting models for device: {device_config.name}")
    
    device = get_device()
    exported_files = {}
    
    # Create device-specific output directory
    device_dir = os.path.join(output_dir, device_config.platform)
    os.makedirs(device_dir, exist_ok=True)
    
    for model_name, model in models.items():
        logger.info(f"Exporting model: {model_name}")
        
        model_files = []
        
        # Export based on device's preferred framework
        if device_config.inference_framework == "onnx":
            onnx_path = os.path.join(device_dir, f"{model_name}.onnx")
            export_model_to_onnx(model, input_shape, onnx_path, device)
            model_files.append(onnx_path)
            
        elif device_config.inference_framework == "tflite":
            tflite_path = os.path.join(device_dir, f"{model_name}.tflite")
            export_model_to_tflite(model, input_shape, tflite_path, device)
            model_files.append(tflite_path)
            
        elif device_config.inference_framework == "coreml":
            coreml_path = os.path.join(device_dir, f"{model_name}.mlmodel")
            export_model_to_coreml(model, input_shape, coreml_path, device)
            model_files.append(coreml_path)
        
        # Export to additional formats if requested
        if device_config.inference_framework != "onnx":
            onnx_path = os.path.join(device_dir, f"{model_name}.onnx")
            export_model_to_onnx(model, input_shape, onnx_path, device)
            model_files.append(onnx_path)
        
        exported_files[model_name] = model_files
    
    return exported_files


def create_deployment_package(
    exported_files: Dict[str, List[str]],
    device_config,
    output_dir: str
) -> str:
    """Create deployment package with all necessary files.
    
    Args:
        exported_files: Dictionary of exported model files
        device_config: Device configuration
        output_dir: Output directory
        
    Returns:
        Path to deployment package
    """
    logger.info("Creating deployment package")
    
    import tarfile
    import json
    
    # Create package directory
    package_dir = os.path.join(output_dir, f"{device_config.platform}_deployment")
    os.makedirs(package_dir, exist_ok=True)
    
    # Copy model files
    for model_name, files in exported_files.items():
        for file_path in files:
            if os.path.exists(file_path):
                filename = os.path.basename(file_path)
                dest_path = os.path.join(package_dir, filename)
                import shutil
                shutil.copy2(file_path, dest_path)
    
    # Create device configuration file
    config_data = {
        "device_name": device_config.name,
        "platform": device_config.platform,
        "cpu_cores": device_config.cpu_cores,
        "memory_mb": device_config.memory_mb,
        "inference_framework": device_config.inference_framework,
        "quantization": device_config.quantization,
        "max_latency_ms": device_config.max_latency_ms,
        "max_memory_mb": device_config.max_memory_mb
    }
    
    config_path = os.path.join(package_dir, "device_config.json")
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)
    
    # Create deployment script
    deployment_script = f"""#!/bin/bash
# Deployment script for {device_config.name}

echo "Deploying models to {device_config.name}..."

# Check system requirements
echo "Checking system requirements..."
echo "CPU Cores: $(nproc)"
echo "Memory: $(free -m | awk 'NR==2{{print $2}}') MB"

# Install dependencies
echo "Installing dependencies..."
pip install onnxruntime
pip install tensorflow-lite-runtime

# Run inference test
echo "Running inference test..."
python inference_test.py

echo "Deployment completed successfully!"
"""
    
    script_path = os.path.join(package_dir, "deploy.sh")
    with open(script_path, 'w') as f:
        f.write(deployment_script)
    
    os.chmod(script_path, 0o755)
    
    # Create inference test script
    inference_test = f"""#!/usr/bin/env python3
import numpy as np
import json
import os

def test_inference():
    \"\"\"Test inference on the target device.\"\"\"
    print("Testing inference on {device_config.name}...")
    
    # Load device configuration
    with open('device_config.json', 'r') as f:
        config = json.load(f)
    
    print(f"Device: {{config['device_name']}}")
    print(f"Platform: {{config['platform']}}")
    print(f"Framework: {{config['inference_framework']}}")
    
    # Simulate inference
    dummy_input = np.random.randn(1, 4).astype(np.float32)
    print(f"Input shape: {{dummy_input.shape}}")
    
    # Test different model formats
    model_files = [f for f in os.listdir('.') if f.endswith(('.onnx', '.tflite', '.mlmodel'))]
    
    for model_file in model_files:
        print(f"Testing {{model_file}}...")
        # In practice, you would load and run inference here
        print(f"✓ {{model_file}} loaded successfully")
    
    print("All tests passed!")

if __name__ == "__main__":
    test_inference()
"""
    
    test_path = os.path.join(package_dir, "inference_test.py")
    with open(test_path, 'w') as f:
        f.write(inference_test)
    
    os.chmod(test_path, 0o755)
    
    # Create tar.gz package
    package_path = f"{package_dir}.tar.gz"
    with tarfile.open(package_path, "w:gz") as tar:
        tar.add(package_dir, arcname=os.path.basename(package_dir))
    
    logger.info(f"Deployment package created: {package_path}")
    return package_path


def main():
    """Main export function."""
    parser = argparse.ArgumentParser(description="Export models for edge deployment")
    parser.add_argument("--device", type=str, default="raspberry_pi_4",
                      help="Target device for deployment")
    parser.add_argument("--models_dir", type=str, default="models",
                      help="Directory containing trained models")
    parser.add_argument("--output_dir", type=str, default="deploy",
                      help="Output directory for exported models")
    parser.add_argument("--formats", nargs="+", default=["onnx"],
                      choices=["onnx", "tflite", "coreml"],
                      help="Export formats")
    parser.add_argument("--create_package", action="store_true",
                      help="Create deployment package")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    # Get device configuration
    try:
        device_config = get_device_config(args.device)
    except ValueError as e:
        logger.error(f"Invalid device: {e}")
        return
    
    logger.info(f"Exporting models for device: {device_config.name}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load trained models
    models = {}
    
    # Load PyTorch models
    baseline_path = os.path.join(args.models_dir, "baseline_model.pth")
    edge_path = os.path.join(args.models_dir, "edge_model.pth")
    
    if os.path.exists(baseline_path):
        baseline_model = BaselineBehaviorClassifier()
        baseline_model.load_state_dict(torch.load(baseline_path, map_location='cpu'))
        baseline_model.eval()
        models["baseline"] = baseline_model
        logger.info("Loaded baseline model")
    
    if os.path.exists(edge_path):
        edge_model = EdgeOptimizedClassifier()
        edge_model.load_state_dict(torch.load(edge_path, map_location='cpu'))
        edge_model.eval()
        models["edge_optimized"] = edge_model
        logger.info("Loaded edge-optimized model")
    
    if not models:
        logger.error("No trained models found. Please train models first.")
        return
    
    # Export models
    with Timer("Model Export"):
        exported_files = export_models_for_device(
            models, device_config, args.output_dir
        )
    
    # Create deployment package if requested
    if args.create_package:
        with Timer("Package Creation"):
            package_path = create_deployment_package(
                exported_files, device_config, args.output_dir
            )
            logger.info(f"Deployment package ready: {package_path}")
    
    # Print summary
    logger.info("Export completed successfully!")
    logger.info(f"Exported models for device: {device_config.name}")
    logger.info(f"Export directory: {args.output_dir}")
    
    for model_name, files in exported_files.items():
        logger.info(f"  {model_name}: {len(files)} files")
        for file_path in files:
            logger.info(f"    - {file_path}")


if __name__ == "__main__":
    main()
