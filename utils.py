"""
utils.py
========
Modul utilitas untuk sistem Digital Twin.
Berisi fungsi helper yang digunakan di seluruh sistem.
"""

import os
import sys
import time
import logging
import json
from typing import Dict, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd


def setup_logging(log_dir: str = "logs", 
                  log_level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging untuk sistem.
    
    Parameters:
    -----------
    log_dir : str
        Direktori untuk file log
    log_level : int
        Level logging
        
    Returns:
    --------
    logger : logging.Logger
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"digital_twin_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger('DigitalTwin')
    logger.info(f"Logging initialized: {log_file}")
    
    return logger


def save_json(data: Dict[str, Any], 
              filepath: str, 
              indent: int = 2) -> bool:
    """
    Menyimpan dictionary ke file JSON.
    
    Parameters:
    -----------
    data : dict
        Data yang akan disimpan
    filepath : str
        Path file output
    indent : int
        Indentasi JSON
        
    Returns:
    --------
    success : bool
        True jika berhasil
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=indent, default=str)
        
        return True
    except Exception as e:
        print(f"Error saving JSON: {str(e)}")
        return False


def load_json(filepath: str) -> Optional[Dict[str, Any]]:
    """
    Memuat data dari file JSON.
    
    Parameters:
    -----------
    filepath : str
        Path file JSON
        
    Returns:
    --------
    data : dict or None
        Data dari file JSON
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading JSON: {str(e)}")
        return None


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
        String format waktu
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def print_progress_bar(iteration: int, 
                      total: int, 
                      prefix: str = '', 
                      suffix: str = '', 
                      length: int = 50):
    """
    Print progress bar ke console.
    
    Parameters:
    -----------
    iteration : int
        Iterasi saat ini
    total : int
        Total iterasi
    prefix : str
        String prefix
    suffix : str
        String suffix
    length : int
        Panjang bar
    """
    percent = 100 * (iteration / float(total))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    
    print(f'\\r{prefix} |{bar}| {percent:.1f}% {suffix}', end='', flush=True)
    
    if iteration == total:
        print()


def calculate_statistics(data: np.ndarray) -> Dict[str, float]:
    """
    Menghitung statistik dasar untuk array.
    
    Parameters:
    -----------
    data : np.ndarray
        Array data
        
    Returns:
    --------
    stats : dict
        Dictionary statistik
    """
    return {
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'min': float(np.min(data)),
        'max': float(np.max(data)),
        'median': float(np.median(data)),
        'q25': float(np.percentile(data, 25)),
        'q75': float(np.percentile(data, 75))
    }


def check_file_exists(filepath: str, 
                      create_dir: bool = True) -> bool:
    """
    Memeriksa apakah file exists, dengan opsi membuat direktori.
    
    Parameters:
    -----------
    filepath : str
        Path file
    create_dir : bool
        Buat direktori jika belum ada
        
    Returns:
    --------
    exists : bool
        True jika file exists
    """
    if create_dir:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    return os.path.exists(filepath)


def get_file_size(filepath: str, 
                  unit: str = 'KB') -> float:
    """
    Mendapatkan ukuran file.
    
    Parameters:
    -----------
    filepath : str
        Path file
    unit : str
        Unit ukuran ('B', 'KB', 'MB', 'GB')
        
    Returns:
    --------
    size : float
        Ukuran file dalam unit yang diminta
    """
    if not os.path.exists(filepath):
        return 0.0
    
    size_bytes = os.path.getsize(filepath)
    
    units = {
        'B': 1,
        'KB': 1024,
        'MB': 1024**2,
        'GB': 1024**3
    }
    
    return size_bytes / units.get(unit, 1024)


def generate_timestamp() -> str:
    """
    Generate timestamp string.
    
    Returns:
    --------
    timestamp : str
        Timestamp dalam format YYYYMMDD_HHMMSS
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_divide(numerator: float, 
                denominator: float, 
                default: float = 0.0) -> float:
    """
    Pembagian aman dengan handling division by zero.
    
    Parameters:
    -----------
    numerator : float
        Pembilang
    denominator : float
        Penyebut
    default : float
        Nilai default jika division by zero
        
    Returns:
    --------
    result : float
        Hasil pembagian atau default
    """
    if denominator == 0:
        return default
    return numerator / denominator


def clip_values(values: np.ndarray, 
                min_val: Optional[float] = None, 
                max_val: Optional[float] = None) -> np.ndarray:
    """
    Clip nilai array ke range tertentu.
    
    Parameters:
    -----------
    values : np.ndarray
        Array nilai
    min_val : float
        Nilai minimum
    max_val : float
        Nilai maximum
        
    Returns:
    --------
    clipped : np.ndarray
        Array yang telah di-clip
    """
    if min_val is not None and max_val is not None:
        return np.clip(values, min_val, max_val)
    elif min_val is not None:
        return np.maximum(values, min_val)
    elif max_val is not None:
        return np.minimum(values, max_val)
    return values


def moving_average(data: np.ndarray, 
                   window: int = 10) -> np.ndarray:
    """
    Menghitung moving average.
    
    Parameters:
    -----------
    data : np.ndarray
        Array data
    window : int
        Ukuran window
        
    Returns:
    --------
    smoothed : np.ndarray
        Data yang telah di-smooth
    """
    if window <= 1:
        return data
    
    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / window


def normalize_data(data: np.ndarray, 
                   method: str = 'minmax') -> np.ndarray:
    """
    Normalisasi data.
    
    Parameters:
    -----------
    data : np.ndarray
        Array data
    method : str
        Metode normalisasi ('minmax', 'zscore', 'robust')
        
    Returns:
    --------
    normalized : np.ndarray
        Data yang telah dinormalisasi
    """
    if method == 'minmax':
        min_val = np.min(data)
        max_val = np.max(data)
        if max_val == min_val:
            return np.zeros_like(data)
        return (data - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return np.zeros_like(data)
        return (data - mean) / std
    
    elif method == 'robust':
        median = np.median(data)
        q25 = np.percentile(data, 25)
        q75 = np.percentile(data, 75)
        iqr = q75 - q25
        if iqr == 0:
            return np.zeros_like(data)
        return (data - median) / iqr
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


class Timer:
    """
    Context manager untuk timing execution.
    """
    
    def __init__(self, name: str = "Operation", logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        if self.logger:
            self.logger.info(f"Starting: {self.name}")
        else:
            print(f"[Timer] Starting: {self.name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        elapsed = self.end_time - self.start_time
        
        if self.logger:
            self.logger.info(f"Completed: {self.name} in {format_time(elapsed)}")
        else:
            print(f"[Timer] Completed: {self.name} in {format_time(elapsed)}")
    
    @property
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.end_time is None:
            return time.time() - self.start_time
        return self.end_time - self.start_time


def print_system_info():
    """
    Print informasi sistem.
    """
    import platform
    
    print("=" * 60)
    print("SYSTEM INFORMATION")
    print("=" * 60)
    print(f"Platform: {platform.platform()}")
    print(f"Python: {platform.python_version()}")
    print(f"Processor: {platform.processor()}")
    
    try:
        import tensorflow as tf
        print(f"TensorFlow: {tf.__version__}")
        print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    except ImportError:
        print("TensorFlow: Not installed")
    
    try:
        import numpy as np
        print(f"NumPy: {np.__version__}")
    except ImportError:
        pass
    
    try:
        import pandas as pd
        print(f"Pandas: {pd.__version__}")
    except ImportError:
        pass
    
    try:
        import pyvista as pv
        print(f"PyVista: {pv.__version__}")
    except ImportError:
        pass
    
    print("=" * 60)


if __name__ == "__main__":
    print_system_info()
    
    # Test utilities
    print("\\nTesting utilities...")
    
    with Timer("Test operation"):
        time.sleep(0.1)
    
    test_data = np.random.randn(1000)
    stats = calculate_statistics(test_data)
    print(f"\\nStatistics: {stats}")
    
    print("\\nAll utilities working!")
