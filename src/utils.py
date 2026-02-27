"""
utils.py
========
Utility functions untuk Digital Twin Prescriptive Maintenance System.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List, Optional, Any
from sklearn.metrics import confusion_matrix, classification_report
import logging
from pathlib import Path
import joblib

try:
    from .config import OUTPUT_DIR, LOGS_DIR
except ImportError:
    from src.config import OUTPUT_DIR, LOGS_DIR


logger = logging.getLogger(__name__)


def create_sequences(data: np.ndarray, 
                     labels: np.ndarray, 
                     lookback: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membuat sequences untuk LSTM dari time series data.
    
    Parameters:
    -----------
    data : np.ndarray
        Array fitur (n_samples, n_features)
    labels : np.ndarray
        Array label (n_samples,)
    lookback : int
        Window size (timesteps)
        
    Returns:
    --------
    X : np.ndarray
        Sequences (n_sequences, lookback, n_features)
    y : np.ndarray
        Labels untuk setiap sequence
    """
    X, y = [], []
    
    for i in range(len(data) - lookback):
        X.append(data[i:(i + lookback)])
        y.append(labels[i + lookback])
    
    return np.array(X), np.array(y)


def calculate_metrics(y_true: np.ndarray, 
                     y_pred: np.ndarray,
                     average: str = 'weighted') -> Dict[str, float]:
    """
    Hitung metrik klasifikasi.
    
    Parameters:
    -----------
    y_true : np.ndarray
        Label sebenarnya
    y_pred : np.ndarray
        Label prediksi
    average : str
        Method averaging untuk multi-class
        
    Returns:
    --------
    metrics : dict
        Dictionary dengan metrik
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
    }
    
    return metrics


def plot_training_history(history: Dict[str, List[float]], 
                         save_path: str = None,
                         show: bool = False):
    """
    Plot training history (loss dan accuracy).
    
    Parameters:
    -----------
    history : dict
        Training history dari model.fit()
    save_path : str
        Path untuk menyimpan plot
    show : bool
        Tampilkan plot dengan plt.show()
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    axes[0].plot(history['loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    axes[1].plot(history['accuracy'], label='Train Accuracy')
    axes[1].plot(history['val_accuracy'], label='Val Accuracy')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          class_names: List[str] = None,
                          save_path: str = None,
                          show: bool = False):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    class_names : list
        List nama kelas
    save_path : str
        Path untuk menyimpan plot
    show : bool
        Tampilkan plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names or range(len(cm)),
                yticklabels=class_names or range(len(cm)))
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_json(data: Dict, filepath: str):
    """
    Simpan dictionary ke file JSON.
    
    Parameters:
    -----------
    data : dict
        Data yang akan disimpan
    filepath : str
        Path file output
    """
    # Convert numpy types to native Python types
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                               np.int16, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj
    
    converted_data = convert(data)
    
    with open(filepath, 'w') as f:
        json.dump(converted_data, f, indent=2)
    
    logger.info(f"JSON saved to: {filepath}")


def load_json(filepath: str) -> Dict:
    """
    Load data dari file JSON.
    
    Parameters:
    -----------
    filepath : str
        Path file JSON
        
    Returns:
    --------
    data : dict
        Dictionary dari JSON
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return data


def setup_logging(log_dir: str = None, 
                 log_level: int = logging.INFO,
                 log_file: str = 'digital_twin.log'):
    """
    Setup logging configuration.
    
    Parameters:
    -----------
    log_dir : str
        Direktori untuk log file
    log_level : int
        Level logging (DEBUG, INFO, WARNING, ERROR)
    log_file : str
        Nama file log
    """
    if log_dir is None:
        log_dir = LOGS_DIR
    
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_path = log_dir / log_file
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    
    logger.info(f"Logging setup complete. Log file: {log_path}")


def ensure_dir(directory: str):
    """
    Pastikan direktori ada, buat jika belum ada.
    
    Parameters:
    -----------
    directory : str
        Path direktori
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def get_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    """
    Dapatkan feature importance dari model (jika tersedia).
    
    Parameters:
    -----------
    model : tf.keras.Model atau sklearn model
        Model yang akan dianalisis
    feature_names : list
        List nama fitur
        
    Returns:
    --------
    importance_df : pd.DataFrame
        DataFrame dengan feature importance
    """
    # For tree-based models
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    # For linear models
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        logger.warning("Model does not have feature_importances_ or coef_")
        return pd.DataFrame()
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return importance_df


def resample_data(df: pd.DataFrame, 
                 target_rate: float, 
                 current_rate: float,
                 time_col: str = 'time') -> pd.DataFrame:
    """
    Resample time series data ke target sampling rate.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan data time series
    target_rate : float
        Target sampling rate (Hz)
    current_rate : float
        Current sampling rate (Hz)
    time_col : str
        Nama kolom waktu
        
    Returns:
    --------
    resampled_df : pd.DataFrame
        DataFrame yang telah di-resample
    """
    # Calculate resampling factor
    factor = int(current_rate / target_rate)
    
    if factor <= 1:
        return df
    
    # Downsample by taking every nth sample
    resampled_df = df.iloc[::factor].reset_index(drop=True)
    
    logger.info(f"Resampled from {len(df)} to {len(resampled_df)} samples "
               f"(factor: {factor})")
    
    return resampled_df


def smooth_signal(signal: np.ndarray, 
               window_size: int = 10,
               method: str = 'moving_average') -> np.ndarray:
    """
    Smooth signal dengan berbagai metode.
    
    Parameters:
    -----------
    signal : np.ndarray
        Input signal
    window_size : int
        Window size untuk smoothing
    method : str
        'moving_average', 'exponential', atau 'savgol'
        
    Returns:
    --------
    smoothed : np.ndarray
        Smoothed signal
    """
    if method == 'moving_average':
        smoothed = np.convolve(signal, np.ones(window_size)/window_size, mode='same')
    elif method == 'exponential':
        alpha = 2 / (window_size + 1)
        smoothed = np.zeros_like(signal)
        smoothed[0] = signal[0]
        for i in range(1, len(signal)):
            smoothed[i] = alpha * signal[i] + (1 - alpha) * smoothed[i-1]
    elif method == 'savgol':
        from scipy.signal import savgol_filter
        smoothed = savgol_filter(signal, window_size, 3)
    else:
        raise ValueError(f"Unknown smoothing method: {method}")
    
    return smoothed


def detect_anomalies(data: np.ndarray,
                    method: str = 'zscore',
                    threshold: float = 3.0) -> np.ndarray:
    """
    Deteksi anomali dalam data.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data
    method : str
        'zscore', 'iqr', atau 'isolation_forest'
    threshold : float
        Threshold untuk deteksi
        
    Returns:
    --------
    anomalies : np.ndarray
        Boolean array (True untuk anomali)
    """
    if method == 'zscore':
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        anomalies = z_scores > threshold
    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        anomalies = (data < lower_bound) | (data > upper_bound)
    elif method == 'isolation_forest':
        from sklearn.ensemble import IsolationForest
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        anomalies = iso_forest.fit_predict(data.reshape(-1, 1)) == -1
    else:
        raise ValueError(f"Unknown anomaly detection method: {method}")
    
    return anomalies


def calculate_rul(current_value: float,
                 threshold: float,
                 degradation_rate: float) -> float:
    """
    Hitung Remaining Useful Life (RUL).
    
    Parameters:
    -----------
    current_value : float
        Nilai parameter saat ini
    threshold : float
        Threshold failure
    degradation_rate : float
        Laju degradasi per unit waktu
        
    Returns:
    --------
    rul : float
        Remaining Useful Life
    """
    if degradation_rate <= 0:
        return np.inf
    
    remaining = threshold - current_value
    rul = remaining / degradation_rate
    
    return max(0, rul)


def format_time(seconds: float) -> str:
    """
    Format detik ke string yang readable.
    
    Parameters:
    -----------
    seconds : float
        Waktu dalam detik
        
    Returns:
    --------
    time_str : str
        Formatted time string (e.g., "2h 30m 45s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")
    
    return " ".join(parts)


def batch_predict(model, 
                 X: np.ndarray, 
                 batch_size: int = 32) -> np.ndarray:
    """
    Prediksi dalam batch untuk menghemat memory.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model untuk prediksi
    X : np.ndarray
        Input data
    batch_size : int
        Ukuran batch
        
    Returns:
    --------
    predictions : np.ndarray
        Hasil prediksi
    """
    predictions = []
    
    for i in range(0, len(X), batch_size):
        batch = X[i:i+batch_size]
        batch_pred = model.predict(batch, verbose=0)
        predictions.append(batch_pred)
    
    return np.concatenate(predictions, axis=0)


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test create_sequences
    data = np.random.randn(1000, 6)
    labels = np.random.randint(0, 4, 1000)
    X, y = create_sequences(data, labels, lookback=96)
    print(f"Sequences created: X shape={X.shape}, y shape={y.shape}")
    
    # Test calculate_metrics
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3, 0, 1, 2, 2])
    metrics = calculate_metrics(y_true, y_pred)
    print(f"Metrics: {metrics}")
    
    # Test format_time
    print(f"Formatted time: {format_time(9045)}")
    
    print("All utility functions working!")
