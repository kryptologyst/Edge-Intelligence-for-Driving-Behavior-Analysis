"""Comprehensive evaluation metrics for model quality and edge performance."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

from ..models.compression import ModelBenchmark
from ..utils import Timer, format_time, format_size

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for accuracy and edge performance."""
    
    def __init__(self, device: str = "cpu") -> None:
        """Initialize the evaluator.
        
        Args:
            device: Device for evaluation
        """
        self.device = device
        self.results = {}
        
    def evaluate_accuracy(
        self,
        model: nn.Module,
        X_test: np.ndarray,
        y_test: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Evaluate model accuracy metrics.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            threshold: Classification threshold
            
        Returns:
            Dictionary of accuracy metrics
        """
        model.eval()
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(self.device)
            predictions = model(X_tensor).cpu().numpy().flatten()
        
        # Convert probabilities to binary predictions
        y_pred = (predictions > threshold).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # Calculate AUC if we have probabilities
        try:
            auc = roc_auc_score(y_test, predictions)
        except ValueError:
            auc = 0.0
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "auc": auc,
            "threshold": threshold
        }
        
        logger.info(f"Accuracy evaluation completed: {accuracy:.4f}")
        return metrics
    
    def evaluate_efficiency(
        self,
        model: nn.Module,
        input_shape: Tuple[int, ...],
        num_runs: int = 100
    ) -> Dict[str, float]:
        """Evaluate model efficiency metrics.
        
        Args:
            model: Model to evaluate
            input_shape: Input tensor shape
            num_runs: Number of benchmark runs
            
        Returns:
            Dictionary of efficiency metrics
        """
        benchmark = ModelBenchmark(model, self.device)
        
        # Benchmark latency
        latency_stats = benchmark.benchmark_latency(input_shape, num_runs)
        
        # Benchmark memory usage
        memory_stats = benchmark.benchmark_memory_usage(input_shape)
        
        # Calculate model size
        model_size_mb = self._calculate_model_size(model)
        
        # Calculate throughput
        mean_latency_s = latency_stats["mean_latency_ms"] / 1000.0
        throughput_fps = 1.0 / mean_latency_s if mean_latency_s > 0 else 0
        
        efficiency_metrics = {
            **latency_stats,
            **memory_stats,
            "model_size_mb": model_size_mb,
            "throughput_fps": throughput_fps,
            "efficiency_score": self._calculate_efficiency_score(
                latency_stats["mean_latency_ms"],
                model_size_mb,
                memory_stats.get("peak_memory_mb", 0)
            )
        }
        
        logger.info(f"Efficiency evaluation completed: {throughput_fps:.2f} FPS")
        return efficiency_metrics
    
    def _calculate_model_size(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        return (param_size + buffer_size) / 1024**2
    
    def _calculate_efficiency_score(
        self, 
        latency_ms: float, 
        model_size_mb: float, 
        memory_mb: float
    ) -> float:
        """Calculate overall efficiency score (higher is better)."""
        # Normalize metrics (lower is better for latency, size, memory)
        latency_score = max(0, 1 - latency_ms / 1000)  # Penalty for >1s latency
        size_score = max(0, 1 - model_size_mb / 100)  # Penalty for >100MB
        memory_score = max(0, 1 - memory_mb / 1000)   # Penalty for >1GB memory
        
        # Weighted combination
        efficiency_score = (
            0.4 * latency_score + 
            0.3 * size_score + 
            0.3 * memory_score
        )
        
        return efficiency_score
    
    def evaluate_robustness(
        self,
        model: nn.Module,
        X_test: np.ndarray,
        y_test: np.ndarray,
        noise_levels: List[float] = [0.01, 0.05, 0.1, 0.2]
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate model robustness to noise.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            noise_levels: List of noise standard deviations
            
        Returns:
            Dictionary of robustness results
        """
        robustness_results = {}
        
        for noise_level in noise_levels:
            # Add Gaussian noise
            noise = np.random.normal(0, noise_level, X_test.shape)
            X_noisy = X_test + noise
            
            # Evaluate on noisy data
            metrics = self.evaluate_accuracy(model, X_noisy, y_test)
            robustness_results[f"noise_{noise_level}"] = metrics
            
            logger.info(f"Robustness evaluation for noise {noise_level}: {metrics['accuracy']:.4f}")
        
        return robustness_results
    
    def compare_models(
        self,
        models: Dict[str, nn.Module],
        X_test: np.ndarray,
        y_test: np.ndarray,
        input_shape: Tuple[int, ...]
    ) -> pd.DataFrame:
        """Compare multiple models across all metrics.
        
        Args:
            models: Dictionary of model names and models
            X_test: Test features
            y_test: Test labels
            input_shape: Input tensor shape
            
        Returns:
            DataFrame with comparison results
        """
        comparison_results = []
        
        for model_name, model in models.items():
            logger.info(f"Evaluating model: {model_name}")
            
            # Accuracy metrics
            accuracy_metrics = self.evaluate_accuracy(model, X_test, y_test)
            
            # Efficiency metrics
            efficiency_metrics = self.evaluate_efficiency(model, input_shape)
            
            # Combine results
            model_results = {
                "model_name": model_name,
                **accuracy_metrics,
                **efficiency_metrics
            }
            
            comparison_results.append(model_results)
        
        return pd.DataFrame(comparison_results)


class VisualizationGenerator:
    """Generate visualizations for model evaluation results."""
    
    def __init__(self, output_dir: str = "assets") -> None:
        """Initialize the visualization generator.
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir
        
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save_path: Optional path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['Normal', 'Aggressive'],
            yticklabels=['Normal', 'Aggressive']
        )
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/confusion_matrix_{model_name.lower()}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """Plot ROC curve.
        
        Args:
            y_true: True labels
            y_scores: Prediction scores
            model_name: Name of the model
            save_path: Optional path to save the plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc = roc_auc_score(y_true, y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/roc_curve_{model_name.lower()}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_latency_histogram(
        self,
        latencies: List[float],
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """Plot latency histogram.
        
        Args:
            latencies: List of latency measurements
            model_name: Name of the model
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 6))
        plt.hist(latencies, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Latency (ms)')
        plt.ylabel('Frequency')
        plt.title(f'Latency Distribution - {model_name}')
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        mean_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        plt.axvline(mean_latency, color='red', linestyle='--', label=f'Mean: {mean_latency:.2f}ms')
        plt.axvline(p95_latency, color='orange', linestyle='--', label=f'P95: {p95_latency:.2f}ms')
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/latency_histogram_{model_name.lower()}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metrics: List[str] = ["accuracy", "f1_score", "mean_latency_ms", "model_size_mb"],
        save_path: Optional[str] = None
    ) -> None:
        """Plot model comparison across multiple metrics.
        
        Args:
            comparison_df: DataFrame with model comparison results
            metrics: List of metrics to plot
            save_path: Optional path to save the plot
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i >= 4:  # Limit to 4 subplots
                break
                
            ax = axes[i]
            models = comparison_df['model_name']
            values = comparison_df[metric]
            
            bars = ax.bar(models, values, alpha=0.7)
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_ylabel(metric)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}', ha='center', va='bottom')
            
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/model_comparison.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.close()


class PerformanceLeaderboard:
    """Generate performance leaderboard for model comparison."""
    
    def __init__(self) -> None:
        """Initialize the leaderboard."""
        self.results = []
    
    def add_model_result(
        self,
        model_name: str,
        accuracy: float,
        f1_score: float,
        latency_ms: float,
        model_size_mb: float,
        memory_mb: float,
        efficiency_score: float
    ) -> None:
        """Add a model result to the leaderboard.
        
        Args:
            model_name: Name of the model
            accuracy: Model accuracy
            f1_score: F1 score
            latency_ms: Average latency in milliseconds
            model_size_mb: Model size in MB
            memory_mb: Peak memory usage in MB
            efficiency_score: Overall efficiency score
        """
        result = {
            "model_name": model_name,
            "accuracy": accuracy,
            "f1_score": f1_score,
            "latency_ms": latency_ms,
            "model_size_mb": model_size_mb,
            "memory_mb": memory_mb,
            "efficiency_score": efficiency_score
        }
        
        self.results.append(result)
    
    def get_leaderboard(self, sort_by: str = "efficiency_score") -> pd.DataFrame:
        """Get the performance leaderboard.
        
        Args:
            sort_by: Metric to sort by
            
        Returns:
            DataFrame with sorted results
        """
        df = pd.DataFrame(self.results)
        
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=False)
        
        return df
    
    def print_leaderboard(self, sort_by: str = "efficiency_score") -> None:
        """Print formatted leaderboard.
        
        Args:
            sort_by: Metric to sort by
        """
        df = self.get_leaderboard(sort_by)
        
        print("\n" + "="*80)
        print("PERFORMANCE LEADERBOARD")
        print("="*80)
        print(f"{'Rank':<4} {'Model':<20} {'Accuracy':<8} {'F1':<6} {'Latency':<8} {'Size':<6} {'Memory':<7} {'Efficiency':<10}")
        print("-"*80)
        
        for i, (_, row) in enumerate(df.iterrows(), 1):
            print(f"{i:<4} {row['model_name']:<20} {row['accuracy']:<8.3f} {row['f1_score']:<6.3f} "
                  f"{row['latency_ms']:<8.1f} {row['model_size_mb']:<6.1f} {row['memory_mb']:<7.1f} "
                  f"{row['efficiency_score']:<10.3f}")
        
        print("="*80)
