"""Configuration files for different deployment targets and model settings."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union
from omegaconf import OmegaConf


@dataclass
class DeviceConfig:
    """Configuration for edge device deployment."""
    
    name: str
    platform: str  # raspberry_pi, jetson, android, ios, mcu
    cpu_cores: int
    memory_mb: int
    storage_mb: int
    power_consumption_mw: int
    inference_framework: str  # onnx, tflite, coreml, tensorrt
    quantization: str  # fp32, int8, int4
    batch_size: int = 1
    max_latency_ms: float = 100.0
    max_memory_mb: float = 50.0


@dataclass
class ModelConfig:
    """Configuration for model training and optimization."""
    
    input_dim: int = 4
    hidden_dims: List[int] = None
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50
    early_stopping_patience: int = 10
    validation_split: float = 0.2
    
    # Compression settings
    pruning_sparsity: float = 0.3
    quantization_bits: int = 8
    distillation_temperature: float = 3.0
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [32, 16]


@dataclass
class DataConfig:
    """Configuration for data pipeline."""
    
    n_samples: int = 1000
    n_vehicles: int = 10
    aggressive_ratio: float = 0.3
    buffer_size: int = 1000
    window_size: int = 5
    sampling_rate_hz: float = 10.0
    
    # Data augmentation
    noise_std: float = 0.1
    dropout_prob: float = 0.05


@dataclass
class CommunicationConfig:
    """Configuration for IoT communication protocols."""
    
    mqtt_broker: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic: str = "vehicle/telemetry"
    mqtt_qos: int = 1
    
    websocket_host: str = "localhost"
    websocket_port: int = 8765
    
    # Security settings
    use_tls: bool = False
    auth_token: Optional[str] = None


# Predefined device configurations
DEVICE_CONFIGS = {
    "raspberry_pi_4": DeviceConfig(
        name="Raspberry Pi 4",
        platform="raspberry_pi",
        cpu_cores=4,
        memory_mb=4000,
        storage_mb=32000,
        power_consumption_mw=3000,
        inference_framework="onnx",
        quantization="int8",
        max_latency_ms=200.0,
        max_memory_mb=100.0
    ),
    
    "jetson_nano": DeviceConfig(
        name="Jetson Nano",
        platform="jetson",
        cpu_cores=4,
        memory_mb=4000,
        storage_mb=16000,
        power_consumption_mw=5000,
        inference_framework="tensorrt",
        quantization="int8",
        max_latency_ms=50.0,
        max_memory_mb=200.0
    ),
    
    "jetson_xavier": DeviceConfig(
        name="Jetson Xavier NX",
        platform="jetson",
        cpu_cores=6,
        memory_mb=8000,
        storage_mb=32000,
        power_consumption_mw=10000,
        inference_framework="tensorrt",
        quantization="fp16",
        max_latency_ms=20.0,
        max_memory_mb=500.0
    ),
    
    "android_mobile": DeviceConfig(
        name="Android Mobile",
        platform="android",
        cpu_cores=8,
        memory_mb=6000,
        storage_mb=128000,
        power_consumption_mw=2000,
        inference_framework="tflite",
        quantization="int8",
        max_latency_ms=100.0,
        max_memory_mb=50.0
    ),
    
    "ios_mobile": DeviceConfig(
        name="iOS Mobile",
        platform="ios",
        cpu_cores=6,
        memory_mb=4000,
        storage_mb=128000,
        power_consumption_mw=1500,
        inference_framework="coreml",
        quantization="int8",
        max_latency_ms=80.0,
        max_memory_mb=40.0
    ),
    
    "mcu_stm32": DeviceConfig(
        name="STM32 MCU",
        platform="mcu",
        cpu_cores=1,
        memory_mb=1,
        storage_mb=2,
        power_consumption_mw=100,
        inference_framework="tflite",
        quantization="int8",
        max_latency_ms=1000.0,
        max_memory_mb=0.5
    )
}


def get_device_config(device_name: str) -> DeviceConfig:
    """Get device configuration by name.
    
    Args:
        device_name: Name of the device
        
    Returns:
        Device configuration
        
    Raises:
        ValueError: If device name is not found
    """
    if device_name not in DEVICE_CONFIGS:
        available_devices = list(DEVICE_CONFIGS.keys())
        raise ValueError(
            f"Device '{device_name}' not found. "
            f"Available devices: {available_devices}"
        )
    
    return DEVICE_CONFIGS[device_name]


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    return OmegaConf.load(config_path)


def save_config(config: Dict, config_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    OmegaConf.save(config, config_path)


def create_default_config() -> Dict:
    """Create default configuration dictionary.
    
    Returns:
        Default configuration
    """
    return {
        "model": OmegaConf.structured(ModelConfig()),
        "data": OmegaConf.structured(DataConfig()),
        "communication": OmegaConf.structured(CommunicationConfig()),
        "device": OmegaConf.structured(DEVICE_CONFIGS["raspberry_pi_4"]),
        "training": {
            "seed": 42,
            "log_level": "INFO",
            "save_checkpoints": True,
            "checkpoint_dir": "checkpoints",
            "log_dir": "logs"
        },
        "evaluation": {
            "metrics": ["accuracy", "precision", "recall", "f1", "latency", "memory"],
            "test_size": 0.2,
            "cross_validation_folds": 5
        },
        "deployment": {
            "export_formats": ["onnx", "tflite", "coreml"],
            "optimization_level": "O2",
            "enable_pruning": True,
            "enable_quantization": True
        }
    }
