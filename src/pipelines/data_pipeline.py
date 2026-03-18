"""Data pipeline and sensor simulation for connected vehicle applications."""

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, AsyncGenerator
import json

import numpy as np
import pandas as pd
from paho.mqtt import client as mqtt_client
import websockets
from websockets.server import WebSocketServerProtocol

from ..utils.seeding import set_deterministic_seed

logger = logging.getLogger(__name__)


@dataclass
class VehicleTelemetry:
    """Data class for vehicle telemetry data."""
    
    timestamp: float
    vehicle_id: str
    speed: float  # km/h
    acceleration: float  # m/s^2
    brake_pressure: float  # psi
    steering_angle: float  # degrees
    engine_rpm: float
    fuel_level: float  # percentage
    latitude: float
    longitude: float
    altitude: float
    
    def to_dict(self) -> Dict[str, Union[str, float]]:
        """Convert to dictionary for serialization."""
        return {
            'timestamp': self.timestamp,
            'vehicle_id': self.vehicle_id,
            'speed': self.speed,
            'acceleration': self.acceleration,
            'brake_pressure': self.brake_pressure,
            'steering_angle': self.steering_angle,
            'engine_rpm': self.engine_rpm,
            'fuel_level': self.fuel_level,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'altitude': self.altitude
        }
    
    def to_feature_vector(self) -> np.ndarray:
        """Convert to feature vector for ML models."""
        return np.array([
            self.speed,
            self.acceleration,
            self.brake_pressure,
            self.steering_angle
        ])


class VehicleSensorSimulator:
    """Simulates vehicle sensors for generating realistic telemetry data."""
    
    def __init__(
        self, 
        vehicle_id: str = "VEH001",
        seed: int = 42,
        driving_style: str = "normal"  # normal, aggressive, conservative
    ) -> None:
        """Initialize the sensor simulator.
        
        Args:
            vehicle_id: Unique identifier for the vehicle
            seed: Random seed for reproducibility
            driving_style: Driving behavior style
        """
        self.vehicle_id = vehicle_id
        self.driving_style = driving_style
        set_deterministic_seed(seed)
        
        # Initialize state variables
        self.current_speed = 0.0
        self.current_acceleration = 0.0
        self.current_position = (40.7128, -74.0060)  # NYC coordinates
        self.current_altitude = 10.0
        
        # Driving style parameters
        self._set_driving_parameters()
        
    def _set_driving_parameters(self) -> None:
        """Set parameters based on driving style."""
        if self.driving_style == "aggressive":
            self.speed_mean = 70.0
            self.speed_std = 15.0
            self.accel_mean = 2.5
            self.accel_std = 1.2
            self.brake_mean = 8.0
            self.brake_std = 4.0
            self.steering_mean = 0.0
            self.steering_std = 20.0
        elif self.driving_style == "conservative":
            self.speed_mean = 45.0
            self.speed_std = 8.0
            self.accel_mean = 1.0
            self.accel_std = 0.5
            self.brake_mean = 3.0
            self.brake_std = 2.0
            self.steering_mean = 0.0
            self.steering_std = 10.0
        else:  # normal
            self.speed_mean = 60.0
            self.speed_std = 10.0
            self.accel_mean = 1.5
            self.accel_std = 0.7
            self.brake_mean = 5.0
            self.brake_std = 3.0
            self.steering_mean = 0.0
            self.steering_std = 15.0
    
    def generate_telemetry(self) -> VehicleTelemetry:
        """Generate a single telemetry reading.
        
        Returns:
            VehicleTelemetry object with simulated sensor data
        """
        # Update speed based on acceleration
        speed_change = np.random.normal(self.accel_mean, self.accel_std)
        self.current_speed = max(0, self.current_speed + speed_change)
        
        # Generate sensor readings
        speed = np.random.normal(self.speed_mean, self.speed_std)
        speed = max(0, min(120, speed))  # Clamp to realistic range
        
        acceleration = np.random.normal(self.accel_mean, self.accel_std)
        acceleration = max(-5.0, min(5.0, acceleration))  # Clamp to realistic range
        
        brake_pressure = np.random.normal(self.brake_mean, self.brake_std)
        brake_pressure = max(0, min(15, brake_pressure))  # Clamp to realistic range
        
        steering_angle = np.random.normal(self.steering_mean, self.steering_std)
        steering_angle = max(-45, min(45, steering_angle))  # Clamp to realistic range
        
        # Generate other sensor data
        engine_rpm = np.random.normal(2000, 500)
        engine_rpm = max(800, min(6000, engine_rpm))
        
        fuel_level = np.random.normal(50, 20)
        fuel_level = max(0, min(100, fuel_level))
        
        # Update position (simplified)
        lat_offset = np.random.normal(0, 0.001)
        lon_offset = np.random.normal(0, 0.001)
        self.current_position = (
            self.current_position[0] + lat_offset,
            self.current_position[1] + lon_offset
        )
        
        altitude_change = np.random.normal(0, 0.5)
        self.current_altitude = max(0, self.current_altitude + altitude_change)
        
        return VehicleTelemetry(
            timestamp=time.time(),
            vehicle_id=self.vehicle_id,
            speed=speed,
            acceleration=acceleration,
            brake_pressure=brake_pressure,
            steering_angle=steering_angle,
            engine_rpm=engine_rpm,
            fuel_level=fuel_level,
            latitude=self.current_position[0],
            longitude=self.current_position[1],
            altitude=self.current_altitude
        )


class TelemetryDataGenerator:
    """Generates synthetic telemetry datasets for training and testing."""
    
    def __init__(self, seed: int = 42) -> None:
        """Initialize the data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        set_deterministic_seed(seed)
        
    def generate_dataset(
        self, 
        n_samples: int = 1000,
        n_vehicles: int = 10,
        aggressive_ratio: float = 0.3
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Generate a synthetic dataset for training.
        
        Args:
            n_samples: Total number of samples
            n_vehicles: Number of different vehicles
            aggressive_ratio: Ratio of aggressive driving samples
            
        Returns:
            Tuple of (features, labels, vehicle_ids)
        """
        features = []
        labels = []
        vehicle_ids = []
        
        n_aggressive = int(n_samples * aggressive_ratio)
        n_normal = n_samples - n_aggressive
        
        # Generate normal driving samples
        for i in range(n_normal):
            vehicle_id = f"VEH{i % n_vehicles:03d}"
            simulator = VehicleSensorSimulator(vehicle_id, seed=i, driving_style="normal")
            telemetry = simulator.generate_telemetry()
            
            features.append(telemetry.to_feature_vector())
            labels.append(0)  # Normal driving
            vehicle_ids.append(vehicle_id)
        
        # Generate aggressive driving samples
        for i in range(n_aggressive):
            vehicle_id = f"VEH{i % n_vehicles:03d}"
            simulator = VehicleSensorSimulator(vehicle_id, seed=i + n_normal, driving_style="aggressive")
            telemetry = simulator.generate_telemetry()
            
            features.append(telemetry.to_feature_vector())
            labels.append(1)  # Aggressive driving
            vehicle_ids.append(vehicle_id)
        
        # Shuffle the data
        indices = np.random.permutation(len(features))
        features = np.array(features)[indices]
        labels = np.array(labels)[indices]
        vehicle_ids = [vehicle_ids[i] for i in indices]
        
        return features, labels, vehicle_ids


class StreamingDataPipeline:
    """Real-time data pipeline for streaming telemetry data."""
    
    def __init__(
        self, 
        buffer_size: int = 1000,
        mqtt_config: Optional[Dict] = None
    ) -> None:
        """Initialize the streaming pipeline.
        
        Args:
            buffer_size: Size of the data buffer
            mqtt_config: MQTT configuration for real-time streaming
        """
        self.buffer_size = buffer_size
        self.data_buffer = deque(maxlen=buffer_size)
        self.mqtt_config = mqtt_config or {
            "broker": "localhost",
            "port": 1883,
            "topic": "vehicle/telemetry"
        }
        self.mqtt_client = None
        
    def start_mqtt_client(self) -> None:
        """Start MQTT client for real-time data streaming."""
        def on_connect(client, userdata, flags, rc):
            if rc == 0:
                logger.info("Connected to MQTT broker")
                client.subscribe(self.mqtt_config["topic"])
            else:
                logger.error(f"Failed to connect to MQTT broker: {rc}")
        
        def on_message(client, userdata, msg):
            try:
                data = json.loads(msg.payload.decode())
                telemetry = VehicleTelemetry(**data)
                self.data_buffer.append(telemetry)
                logger.debug(f"Received telemetry from {telemetry.vehicle_id}")
            except Exception as e:
                logger.error(f"Error processing MQTT message: {e}")
        
        self.mqtt_client = mqtt_client.Client()
        self.mqtt_client.on_connect = on_connect
        self.mqtt_client.on_message = on_message
        
        try:
            self.mqtt_client.connect(
                self.mqtt_config["broker"], 
                self.mqtt_config["port"]
            )
            self.mqtt_client.loop_start()
        except Exception as e:
            logger.error(f"Failed to start MQTT client: {e}")
    
    def stop_mqtt_client(self) -> None:
        """Stop MQTT client."""
        if self.mqtt_client:
            self.mqtt_client.loop_stop()
            self.mqtt_client.disconnect()
    
    async def websocket_server(self, host: str = "localhost", port: int = 8765) -> None:
        """Start WebSocket server for real-time data streaming."""
        async def handle_client(websocket: WebSocketServerProtocol, path: str) -> None:
            logger.info(f"Client connected: {websocket.remote_address}")
            
            try:
                while True:
                    # Send latest telemetry data
                    if self.data_buffer:
                        latest_data = self.data_buffer[-1]
                        await websocket.send(json.dumps(latest_data.to_dict()))
                    
                    await asyncio.sleep(0.1)  # Send data every 100ms
                    
            except websockets.exceptions.ConnectionClosed:
                logger.info(f"Client disconnected: {websocket.remote_address}")
        
        logger.info(f"Starting WebSocket server on {host}:{port}")
        async with websockets.serve(handle_client, host, port):
            await asyncio.Future()  # Run forever
    
    def get_latest_data(self, n_samples: int = 1) -> List[VehicleTelemetry]:
        """Get the latest n samples from the buffer.
        
        Args:
            n_samples: Number of samples to retrieve
            
        Returns:
            List of latest telemetry data
        """
        if len(self.data_buffer) == 0:
            return []
        
        return list(self.data_buffer)[-n_samples:]
    
    def get_buffer_as_dataframe(self) -> pd.DataFrame:
        """Convert buffer to pandas DataFrame.
        
        Returns:
            DataFrame with all buffered telemetry data
        """
        if len(self.data_buffer) == 0:
            return pd.DataFrame()
        
        data = [telemetry.to_dict() for telemetry in self.data_buffer]
        return pd.DataFrame(data)


class DataPreprocessor:
    """Preprocessing utilities for telemetry data."""
    
    def __init__(self) -> None:
        """Initialize the preprocessor."""
        self.scaler = None
        self.is_fitted = False
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler and transform data.
        
        Args:
            X: Input features
            
        Returns:
            Scaled features
        """
        from sklearn.preprocessing import StandardScaler
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        
        return X_scaled
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler.
        
        Args:
            X: Input features
            
        Returns:
            Scaled features
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        return self.scaler.transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data.
        
        Args:
            X: Scaled features
            
        Returns:
            Original scale features
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before inverse_transform")
        
        return self.scaler.inverse_transform(X)
    
    def add_temporal_features(self, X: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Add temporal features using sliding window.
        
        Args:
            X: Input features
            window_size: Size of the sliding window
            
        Returns:
            Features with temporal information
        """
        if len(X) < window_size:
            return X
        
        temporal_features = []
        for i in range(len(X)):
            start_idx = max(0, i - window_size + 1)
            window_data = X[start_idx:i+1]
            
            # Add statistical features
            mean_features = np.mean(window_data, axis=0)
            std_features = np.std(window_data, axis=0)
            max_features = np.max(window_data, axis=0)
            min_features = np.min(window_data, axis=0)
            
            # Combine original and temporal features
            combined_features = np.concatenate([
                X[i],  # Current features
                mean_features,  # Mean over window
                std_features,   # Std over window
                max_features,   # Max over window
                min_features    # Min over window
            ])
            
            temporal_features.append(combined_features)
        
        return np.array(temporal_features)
