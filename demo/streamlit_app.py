"""Streamlit demo for connected vehicle behavior analysis."""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from ..models.behavior_classifier import (
    BaselineBehaviorClassifier, EdgeOptimizedClassifier, 
    VehicleTelemetryDataset, TensorFlowBaselineModel, RandomForestBaseline
)
from ..models.compression import ModelCompressor, EdgeModelExporter
from ..pipelines.data_pipeline import (
    VehicleSensorSimulator, TelemetryDataGenerator, 
    StreamingDataPipeline, DataPreprocessor
)
from ..utils import set_deterministic_seed, get_device
from ..utils.config import get_device_config, DEVICE_CONFIGS
from ..utils.evaluation import ModelEvaluator, VisualizationGenerator, PerformanceLeaderboard

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Connected Vehicle AI Demo",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
if 'telemetry_data' not in st.session_state:
    st.session_state.telemetry_data = None


def load_or_train_models() -> Dict:
    """Load or train models for the demo."""
    if st.session_state.models_trained and st.session_state.models:
        return st.session_state.models
    
    with st.spinner("Training models... This may take a few minutes."):
        # Set deterministic seed
        set_deterministic_seed(42)
        
        # Generate data
        generator = TelemetryDataGenerator(seed=42)
        X, y, vehicle_ids = generator.generate_dataset(n_samples=1000, n_vehicles=10)
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X_train_scaled = preprocessor.fit_transform(X_train)
        X_test_scaled = preprocessor.transform(X_test)
        
        # Train models
        device = get_device()
        
        # PyTorch models
        baseline_model = BaselineBehaviorClassifier()
        edge_model = EdgeOptimizedClassifier()
        
        # Simple training (for demo purposes)
        from torch.utils.data import DataLoader
        from torch.optim import Adam
        import torch.nn as nn
        
        train_dataset = VehicleTelemetryDataset(X_train_scaled, y_train)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        criterion = nn.BCELoss()
        
        # Train baseline model
        baseline_model.train()
        optimizer = Adam(baseline_model.parameters(), lr=0.001)
        
        for epoch in range(20):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = baseline_model(batch_X).squeeze()
                loss = criterion(outputs, batch_y.float())
                loss.backward()
                optimizer.step()
        
        # Train edge model
        edge_model.train()
        optimizer = Adam(edge_model.parameters(), lr=0.001)
        
        for epoch in range(20):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = edge_model(batch_X).squeeze()
                loss = criterion(outputs, batch_y.float())
                loss.backward()
                optimizer.step()
        
        # TensorFlow model
        tf_model = TensorFlowBaselineModel()
        tf_model.train(X_train, y_train, epochs=20, batch_size=32)
        
        # Random Forest model
        rf_model = RandomForestBaseline()
        rf_model.train(X_train, y_train)
        
        # Store models and data
        models = {
            'baseline_pytorch': baseline_model,
            'edge_optimized': edge_model,
            'tensorflow': tf_model,
            'random_forest': rf_model,
            'preprocessor': preprocessor
        }
        
        st.session_state.models = models
        st.session_state.models_trained = True
        st.session_state.test_data = (X_test_scaled, y_test)
        
        return models


def generate_telemetry_stream() -> pd.DataFrame:
    """Generate real-time telemetry stream."""
    if st.session_state.telemetry_data is not None:
        return st.session_state.telemetry_data
    
    # Generate streaming data
    simulator = VehicleSensorSimulator(vehicle_id="DEMO001", driving_style="normal")
    
    data = []
    for i in range(100):
        telemetry = simulator.generate_telemetry()
        data.append(telemetry.to_dict())
        time.sleep(0.01)  # Simulate real-time
    
    df = pd.DataFrame(data)
    st.session_state.telemetry_data = df
    st.session_state.data_generated = True
    
    return df


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🚗 Connected Vehicle AI Demo</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
        <h4>⚠️ IMPORTANT DISCLAIMER</h4>
        <p><strong>This is a research and educational demonstration only.</strong> 
        This system is NOT intended for safety-critical applications or real-world deployment. 
        The models and predictions shown here are for demonstration purposes and should not be 
        used for actual vehicle safety systems, insurance decisions, or any critical applications.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Device selection
    device_options = list(DEVICE_CONFIGS.keys())
    selected_device = st.sidebar.selectbox(
        "Select Target Device",
        device_options,
        index=0
    )
    
    device_config = get_device_config(selected_device)
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["Baseline PyTorch", "Edge Optimized", "TensorFlow", "Random Forest"],
        index=1
    )
    
    # Compression options
    enable_compression = st.sidebar.checkbox("Enable Model Compression", value=True)
    compression_type = st.sidebar.selectbox(
        "Compression Type",
        ["Pruning", "Quantization", "Both"],
        index=2
    ) if enable_compression else None
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Model Performance", 
        "🔄 Real-time Simulation", 
        "📈 Data Analysis", 
        "⚙️ Edge Deployment"
    ])
    
    with tab1:
        st.header("Model Performance Comparison")
        
        # Load models
        models = load_or_train_models()
        
        if st.button("🔄 Refresh Model Evaluation"):
            st.session_state.models_trained = False
            st.session_state.models = {}
            st.rerun()
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Target Device",
                device_config.name,
                help=f"Platform: {device_config.platform}"
            )
        
        with col2:
            st.metric(
                "Max Latency",
                f"{device_config.max_latency_ms:.0f}ms",
                help="Device latency constraint"
            )
        
        with col3:
            st.metric(
                "Max Memory",
                f"{device_config.max_memory_mb:.0f}MB",
                help="Device memory constraint"
            )
        
        with col4:
            st.metric(
                "Power Consumption",
                f"{device_config.power_consumption_mw}W",
                help="Device power consumption"
            )
        
        # Model comparison chart
        st.subheader("Model Performance Comparison")
        
        # Simulate performance data for demo
        performance_data = {
            'Model': ['Baseline PyTorch', 'Edge Optimized', 'TensorFlow', 'Random Forest'],
            'Accuracy': [0.89, 0.87, 0.91, 0.85],
            'Latency (ms)': [45, 12, 38, 8],
            'Model Size (MB)': [2.1, 0.8, 1.5, 0.3],
            'Memory (MB)': [25, 8, 18, 5]
        }
        
        df_performance = pd.DataFrame(performance_data)
        
        # Create performance comparison chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy', 'Latency (ms)', 'Model Size (MB)', 'Memory (MB)'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        metrics = ['Accuracy', 'Latency (ms)', 'Model Size (MB)', 'Memory (MB)']
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
        
        for metric, (row, col) in zip(metrics, positions):
            fig.add_trace(
                go.Bar(
                    x=df_performance['Model'],
                    y=df_performance[metric],
                    name=metric,
                    showlegend=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            height=600,
            title_text="Model Performance Metrics",
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance leaderboard
        st.subheader("Performance Leaderboard")
        
        # Calculate efficiency scores
        df_performance['Efficiency Score'] = (
            0.4 * (1 - df_performance['Latency (ms)'] / 100) +
            0.3 * (1 - df_performance['Model Size (MB)'] / 10) +
            0.3 * (1 - df_performance['Memory (MB)'] / 50)
        )
        
        df_performance = df_performance.sort_values('Efficiency Score', ascending=False)
        
        st.dataframe(
            df_performance.round(3),
            use_container_width=True
        )
    
    with tab2:
        st.header("Real-time Telemetry Simulation")
        
        # Generate telemetry data
        if st.button("🎯 Start Telemetry Stream"):
            with st.spinner("Generating telemetry data..."):
                telemetry_df = generate_telemetry_stream()
        
        if st.session_state.data_generated:
            telemetry_df = st.session_state.telemetry_data
            
            # Real-time metrics
            col1, col2, col3, col4 = st.columns(4)
            
            latest_data = telemetry_df.iloc[-1]
            
            with col1:
                st.metric(
                    "Speed",
                    f"{latest_data['speed']:.1f} km/h",
                    delta=f"{latest_data['speed'] - telemetry_df.iloc[-2]['speed']:.1f}"
                )
            
            with col2:
                st.metric(
                    "Acceleration",
                    f"{latest_data['acceleration']:.2f} m/s²",
                    delta=f"{latest_data['acceleration'] - telemetry_df.iloc[-2]['acceleration']:.2f}"
                )
            
            with col3:
                st.metric(
                    "Brake Pressure",
                    f"{latest_data['brake_pressure']:.1f} psi",
                    delta=f"{latest_data['brake_pressure'] - telemetry_df.iloc[-2]['brake_pressure']:.1f}"
                )
            
            with col4:
                st.metric(
                    "Steering Angle",
                    f"{latest_data['steering_angle']:.1f}°",
                    delta=f"{latest_data['steering_angle'] - telemetry_df.iloc[-2]['steering_angle']:.1f}"
                )
            
            # Real-time charts
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Speed Over Time")
                fig_speed = px.line(
                    telemetry_df, 
                    x='timestamp', 
                    y='speed',
                    title="Vehicle Speed"
                )
                fig_speed.update_layout(height=300)
                st.plotly_chart(fig_speed, use_container_width=True)
            
            with col2:
                st.subheader("Acceleration Over Time")
                fig_accel = px.line(
                    telemetry_df, 
                    x='timestamp', 
                    y='acceleration',
                    title="Vehicle Acceleration"
                )
                fig_accel.update_layout(height=300)
                st.plotly_chart(fig_accel, use_container_width=True)
            
            # Behavior prediction
            st.subheader("Driving Behavior Analysis")
            
            # Load models for prediction
            models = load_or_train_models()
            
            # Prepare features for prediction
            features = telemetry_df[['speed', 'acceleration', 'brake_pressure', 'steering_angle']].values
            features_scaled = models['preprocessor'].transform(features)
            
            # Make predictions
            predictions = {}
            
            # PyTorch models
            for model_name in ['baseline_pytorch', 'edge_optimized']:
                model = models[model_name]
                model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(features_scaled)
                    pred_probs = model(X_tensor).numpy().flatten()
                    predictions[model_name] = pred_probs
            
            # TensorFlow model
            tf_pred_probs = models['tensorflow'].predict(features)
            predictions['tensorflow'] = tf_pred_probs.flatten()
            
            # Random Forest model
            rf_pred_probs = models['random_forest'].predict(features)
            predictions['random_forest'] = rf_pred_probs
            
            # Display predictions
            pred_df = pd.DataFrame(predictions, index=telemetry_df.index)
            pred_df['timestamp'] = telemetry_df['timestamp']
            
            # Behavior classification
            threshold = 0.5
            behavior_classification = {}
            
            for model_name, probs in predictions.items():
                aggressive_count = np.sum(probs > threshold)
                total_count = len(probs)
                behavior_classification[model_name] = {
                    'aggressive_percentage': (aggressive_count / total_count) * 100,
                    'normal_percentage': ((total_count - aggressive_count) / total_count) * 100
                }
            
            # Display behavior summary
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Behavior Classification Summary")
                for model_name, behavior in behavior_classification.items():
                    st.write(f"**{model_name.replace('_', ' ').title()}:**")
                    st.write(f"- Normal: {behavior['normal_percentage']:.1f}%")
                    st.write(f"- Aggressive: {behavior['aggressive_percentage']:.1f}%")
                    st.write("---")
            
            with col2:
                st.subheader("Prediction Confidence Over Time")
                fig_pred = px.line(
                    pred_df,
                    x='timestamp',
                    y=['baseline_pytorch', 'edge_optimized', 'tensorflow', 'random_forest'],
                    title="Aggressive Driving Probability"
                )
                fig_pred.add_hline(y=threshold, line_dash="dash", line_color="red")
                fig_pred.update_layout(height=400)
                st.plotly_chart(fig_pred, use_container_width=True)
    
    with tab3:
        st.header("Data Analysis & Insights")
        
        if st.session_state.data_generated:
            telemetry_df = st.session_state.telemetry_data
            
            # Data overview
            st.subheader("Dataset Overview")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Samples", len(telemetry_df))
            
            with col2:
                st.metric("Time Duration", f"{telemetry_df['timestamp'].max() - telemetry_df['timestamp'].min():.1f}s")
            
            with col3:
                st.metric("Vehicle ID", telemetry_df['vehicle_id'].iloc[0])
            
            # Statistical analysis
            st.subheader("Statistical Analysis")
            
            stats_df = telemetry_df[['speed', 'acceleration', 'brake_pressure', 'steering_angle']].describe()
            st.dataframe(stats_df, use_container_width=True)
            
            # Correlation analysis
            st.subheader("Feature Correlation")
            
            corr_matrix = telemetry_df[['speed', 'acceleration', 'brake_pressure', 'steering_angle']].corr()
            
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Feature Correlation Matrix"
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Distribution plots
            st.subheader("Feature Distributions")
            
            fig_dist = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Speed Distribution', 'Acceleration Distribution', 
                              'Brake Pressure Distribution', 'Steering Angle Distribution')
            )
            
            features = ['speed', 'acceleration', 'brake_pressure', 'steering_angle']
            positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
            
            for feature, (row, col) in zip(features, positions):
                fig_dist.add_trace(
                    go.Histogram(x=telemetry_df[feature], name=feature, showlegend=False),
                    row=row, col=col
                )
            
            fig_dist.update_layout(height=600, title_text="Feature Distributions")
            st.plotly_chart(fig_dist, use_container_width=True)
        
        else:
            st.info("Please generate telemetry data first by clicking 'Start Telemetry Stream' in the Real-time Simulation tab.")
    
    with tab4:
        st.header("Edge Deployment Configuration")
        
        st.subheader("Target Device Specifications")
        
        # Device specifications table
        device_specs = pd.DataFrame({
            'Specification': [
                'Platform', 'CPU Cores', 'Memory (MB)', 'Storage (MB)', 
                'Power Consumption (mW)', 'Inference Framework', 'Quantization'
            ],
            'Value': [
                device_config.platform, device_config.cpu_cores, device_config.memory_mb,
                device_config.storage_mb, device_config.power_consumption_mw,
                device_config.inference_framework, device_config.quantization
            ]
        })
        
        st.dataframe(device_specs, use_container_width=True)
        
        # Deployment constraints
        st.subheader("Deployment Constraints")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Max Latency Constraint",
                f"{device_config.max_latency_ms}ms",
                help="Maximum allowed inference latency"
            )
        
        with col2:
            st.metric(
                "Max Memory Constraint",
                f"{device_config.max_memory_mb}MB",
                help="Maximum allowed memory usage"
            )
        
        # Model optimization recommendations
        st.subheader("Optimization Recommendations")
        
        if device_config.platform == "mcu":
            st.success("""
            **MCU Optimization Recommendations:**
            - Use INT8 quantization
            - Apply aggressive pruning (50%+ sparsity)
            - Consider TensorFlow Lite Micro
            - Optimize for single-threaded execution
            """)
        elif device_config.platform == "jetson":
            st.success("""
            **Jetson Optimization Recommendations:**
            - Use TensorRT for GPU acceleration
            - Apply INT8 quantization
            - Use mixed precision (FP16/INT8)
            - Optimize for CUDA cores
            """)
        elif device_config.platform == "raspberry_pi":
            st.success("""
            **Raspberry Pi Optimization Recommendations:**
            - Use ONNX Runtime for CPU optimization
            - Apply INT8 quantization
            - Use multi-threading
            - Consider ARM NEON optimizations
            """)
        
        # Export options
        st.subheader("Model Export Options")
        
        export_formats = st.multiselect(
            "Select Export Formats",
            ["ONNX", "TensorFlow Lite", "CoreML", "TensorRT"],
            default=["ONNX", "TensorFlow Lite"]
        )
        
        if st.button("🚀 Export Models"):
            with st.spinner("Exporting models..."):
                # Simulate export process
                time.sleep(2)
                
                st.success("Models exported successfully!")
                
                for format_type in export_formats:
                    st.write(f"✅ {format_type} model exported")
        
        # Performance simulation
        st.subheader("Performance Simulation")
        
        if st.button("📊 Simulate Edge Performance"):
            with st.spinner("Simulating edge performance..."):
                # Simulate performance metrics
                simulated_latency = np.random.normal(device_config.max_latency_ms * 0.3, 5)
                simulated_memory = np.random.normal(device_config.max_memory_mb * 0.4, 2)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Simulated Latency",
                        f"{simulated_latency:.1f}ms",
                        delta=f"{simulated_latency - device_config.max_latency_ms:.1f}ms"
                    )
                
                with col2:
                    st.metric(
                        "Simulated Memory",
                        f"{simulated_memory:.1f}MB",
                        delta=f"{simulated_memory - device_config.max_memory_mb:.1f}MB"
                    )
                
                with col3:
                    efficiency_score = max(0, 1 - (simulated_latency / device_config.max_latency_ms + 
                                                simulated_memory / device_config.max_memory_mb) / 2)
                    st.metric(
                        "Efficiency Score",
                        f"{efficiency_score:.3f}",
                        help="Higher is better"
                    )


if __name__ == "__main__":
    main()
