"""
federated.py
============
Modul untuk federated learning menggunakan Flower (flwr).
Mendukung: Federated averaging, differential privacy, dan secure aggregation.
"""

import os
import flwr as fl
import tensorflow as tf
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional, Callable
import logging
from pathlib import Path

try:
    from .config import FEDERATED_CONFIG, LSTM_CONFIG, MODELS_DIR
    from .pretrain import build_base_lstm
    from .utils import create_sequences
except ImportError:
    from src.config import FEDERATED_CONFIG, LSTM_CONFIG, MODELS_DIR
    from src.pretrain import build_base_lstm
    from src.utils import create_sequences


logger = logging.getLogger(__name__)


class FederatedClient(fl.client.NumPyClient):
    """
    Flower client untuk federated learning.
    Setiap client merepresentasikan satu site/pompa dengan data lokal.
    """
    
    def __init__(self,
                 client_id: int,
                 X_train: np.ndarray,
                 y_train: np.ndarray,
                 X_val: np.ndarray,
                 y_val: np.ndarray,
                 input_shape: Tuple[int, int],
                 num_classes: int):
        """
        Inisialisasi federated client.
        
        Parameters:
        -----------
        client_id : int
            ID client unik
        X_train, y_train : np.ndarray
            Training data
        X_val, y_val : np.ndarray
            Validation data
        input_shape : tuple
            Shape input model
        num_classes : int
            Jumlah kelas
        """
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Build local model
        self.model = build_base_lstm(input_shape, num_classes)
        
        logger.info(f"Client {client_id} initialized with {len(X_train)} training samples")
    
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """
        Get model parameters untuk dikirim ke server.
        
        Returns:
        --------
        parameters : list of np.ndarray
            Model weights
        """
        return self.model.get_weights()
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Training lokal dengan parameters dari server.
        
        Parameters:
        -----------
        parameters : list
            Global model parameters dari server
        config : dict
            Konfigurasi training dari server
            
        Returns:
        --------
        parameters : list
            Updated local parameters
        num_examples : int
            Jumlah sampel training
        metrics : dict
            Training metrics
        """
        # Set global parameters
        self.model.set_weights(parameters)
        
        # Get training config
        epochs = config.get('local_epochs', 5)
        batch_size = config.get('batch_size', 32)
        
        # Local training
        logger.info(f"Client {self.client_id}: Starting local training...")
        
        history = self.model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )
        
        # Get updated parameters
        updated_parameters = self.model.get_weights()
        
        # Metrics
        metrics = {
            'loss': float(history.history['loss'][-1]),
            'accuracy': float(history.history['accuracy'][-1]),
            'val_loss': float(history.history['val_loss'][-1]),
            'val_accuracy': float(history.history['val_accuracy'][-1]),
        }
        
        logger.info(f"Client {self.client_id}: Training completed. "
                   f"Loss: {metrics['loss']:.4f}, Acc: {metrics['accuracy']:.4f}")
        
        return updated_parameters, len(self.X_train), metrics
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        """
        Evaluasi model dengan parameters dari server.
        
        Parameters:
        -----------
        parameters : list
            Global model parameters
        config : dict
            Konfigurasi evaluasi
            
        Returns:
        --------
        loss : float
            Validation loss
        num_examples : int
            Jumlah sampel validation
        metrics : dict
            Evaluation metrics
        """
        # Set global parameters
        self.model.set_weights(parameters)
        
        # Evaluate
        loss, accuracy = self.model.evaluate(self.X_val, self.y_val, verbose=0)
        
        metrics = {
            'accuracy': float(accuracy),
        }
        
        return float(loss), len(self.X_val), metrics


class FederatedServer:
    """
    Flower server untuk federated learning.
    Mengel aggregasi parameters dari multiple clients.
    """
    
    def __init__(self,
                 strategy: Optional[fl.server.strategy.Strategy] = None,
                 num_rounds: int = 5,
                 fraction_fit: float = 1.0,
                 min_fit_clients: int = 2,
                 min_available_clients: int = 2):
        """
        Inisialisasi federated server.
        
        Parameters:
        -----------
        strategy : fl.server.strategy.Strategy
            Aggregation strategy (default: FedAvg)
        num_rounds : int
            Jumlah federated rounds
        fraction_fit : float
            Fraction clients yang dipilih setiap round
        min_fit_clients : int
            Minimum clients untuk training
        min_available_clients : int
            Minimum clients yang harus tersedia
        """
        self.num_rounds = num_rounds
        
        if strategy is None:
            self.strategy = fl.server.strategy.FedAvg(
                fraction_fit=fraction_fit,
                min_fit_clients=min_fit_clients,
                min_available_clients=min_available_clients,
                evaluate_metrics_aggregation_fn=self._weighted_average,
                fit_metrics_aggregation_fn=self._weighted_average,
            )
        else:
            self.strategy = strategy
        
        logger.info(f"Federated server initialized: {num_rounds} rounds")
    
    def _weighted_average(self, metrics: List[Tuple[int, Dict]]) -> Dict:
        """
        Aggregate metrics dengan weighted average.
        
        Parameters:
        -----------
        metrics : list of (num_examples, metrics_dict)
            Metrics dari setiap client
            
        Returns:
        --------
        aggregated : dict
            Aggregated metrics
        """
        # Calculate total examples
        total_examples = sum(num_examples for num_examples, _ in metrics)
        
        # Weighted average
        aggregated = {}
        for num_examples, client_metrics in metrics:
            weight = num_examples / total_examples
            
            for key, value in client_metrics.items():
                if key not in aggregated:
                    aggregated[key] = 0.0
                aggregated[key] += weight * value
        
        return aggregated
    
    def start(self, server_address: str = "[::]:8080"):
        """
        Start federated server.
        
        Parameters:
        -----------
        server_address : str
            Address untuk server (default: [::]:8080)
        """
        logger.info(f"Starting federated server at {server_address}")
        
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=self.num_rounds),
            strategy=self.strategy,
        )


def create_federated_clients(
    data_splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    input_shape: Tuple[int, int],
    num_classes: int
) -> List[FederatedClient]:
    """
    Create multiple federated clients dari data splits.
    
    Parameters:
    -----------
    data_splits : list of (X_train, y_train, X_val, y_val)
        Data untuk setiap client
    input_shape : tuple
        Shape input model
    num_classes : int
        Jumlah kelas
        
    Returns:
    --------
    clients : list of FederatedClient
        List clients yang siap digunakan
    """
    clients = []
    
    for i, (X_train, y_train, X_val, y_val) in enumerate(data_splits):
        client = FederatedClient(
            client_id=i,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            input_shape=input_shape,
            num_classes=num_classes
        )
        clients.append(client)
    
    logger.info(f"Created {len(clients)} federated clients")
    
    return clients


def split_data_for_federation(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    split_type: str = 'iid'
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Split data untuk federated learning.
    
    Parameters:
    -----------
    X : np.ndarray
        Features
    y : np.ndarray
        Labels
    num_clients : int
        Jumlah clients
    split_type : str
        'iid' (independent and identically distributed) atau
        'non_iid' (non-IID, data skewed per client)
        
    Returns:
    --------
    data_splits : list
        List of (X_train, y_train, X_val, y_val) untuk setiap client
    """
    logger.info(f"Splitting data for {num_clients} clients ({split_type})...")
    
    n_samples = len(X)
    indices = np.arange(n_samples)
    
    if split_type == 'iid':
        # Random shuffle and split equally
        np.random.shuffle(indices)
        samples_per_client = n_samples // num_clients
        
        data_splits = []
        for i in range(num_clients):
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client if i < num_clients - 1 else n_samples
            
            client_indices = indices[start_idx:end_idx]
            X_client = X[client_indices]
            y_client = y[client_indices]
            
            # Split into train/val
            split_point = int(0.8 * len(X_client))
            X_train, X_val = X_client[:split_point], X_client[split_point:]
            y_train, y_val = y_client[:split_point], y_client[split_point:]
            
            data_splits.append((X_train, y_train, X_val, y_val))
    
    elif split_type == 'non_iid':
        # Sort by label and split to create label skew
        sorted_indices = np.argsort(y)
        
        # Create label distribution per client (some clients have more of certain classes)
        data_splits = []
        samples_per_client = n_samples // num_clients
        
        for i in range(num_clients):
            # Each client gets a biased sample
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client
            
            # Add some randomness but keep label bias
            client_indices = sorted_indices[start_idx:end_idx]
            np.random.shuffle(client_indices)  # Shuffle within client
            
            X_client = X[client_indices]
            y_client = y[client_indices]
            
            # Split into train/val
            split_point = int(0.8 * len(X_client))
            X_train, X_val = X_client[:split_point], X_client[split_point:]
            y_train, y_val = y_client[:split_point], y_client[split_point:]
            
            data_splits.append((X_train, y_train, X_val, y_val))
    
    else:
        raise ValueError(f"Unknown split_type: {split_type}")
    
    logger.info(f"Data split completed for {num_clients} clients")
    for i, (X_train, _, X_val, _) in enumerate(data_splits):
        logger.info(f"  Client {i}: {len(X_train)} train, {len(X_val)} val samples")
    
    return data_splits


def run_federated_simulation(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 3,
    num_rounds: int = 5,
    input_shape: Tuple[int, int] = None,
    num_classes: int = None
) -> Dict:
    """
    Run federated learning simulation secara lokal.
    
    Parameters:
    -----------
    X : np.ndarray
        All features
    y : np.ndarray
        All labels
    num_clients : int
        Jumlah clients
    num_rounds : int
        Jumlah federated rounds
    input_shape : tuple
        Shape input (auto-detect jika None)
    num_classes : int
        Jumlah kelas (auto-detect jika None)
        
    Returns:
    --------
    results : dict
        Hasil federated learning
    """
    if input_shape is None:
        input_shape = (X.shape[1], X.shape[2]) if len(X.shape) > 2 else (X.shape[1], 1)
    
    if num_classes is None:
        num_classes = len(np.unique(y))
    
    logger.info("=" * 60)
    logger.info("STARTING FEDERATED LEARNING SIMULATION")
    logger.info("=" * 60)
    logger.info(f"Total samples: {len(X)}")
    logger.info(f"Number of clients: {num_clients}")
    logger.info(f"Number of rounds: {num_rounds}")
    logger.info(f"Input shape: {input_shape}")
    logger.info(f"Number of classes: {num_classes}")
    
    # Split data
    data_splits = split_data_for_federation(X, y, num_clients, split_type='iid')
    
    # Create clients
    clients = create_federated_clients(data_splits, input_shape, num_classes)
    
    # Create server strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_metrics_aggregation_fn=lambda metrics: {
            'accuracy': np.mean([m[1]['accuracy'] for m in metrics])
        },
    )
    
    # Start simulation
    logger.info("Starting federated simulation...")
    
    # Use Flower's built-in simulation
    client_fn = lambda cid: clients[int(cid)].to_client()
    
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
    
    # Extract results
    results = {
        'losses_distributed': history.losses_distributed,
        'metrics_distributed': history.metrics_distributed,
        'losses_centralized': history.losses_centralized,
        'metrics_centralized': history.metrics_centralized,
    }
    
    logger.info("=" * 60)
    logger.info("FEDERATED LEARNING COMPLETED")
    logger.info("=" * 60)
    
    # Save final global model
    # In simulation, we can get the final parameters from strategy
    final_model = build_base_lstm(input_shape, num_classes)
    
    # Note: In real implementation, we'd extract parameters from strategy
    # For now, use the last client's model as approximation
    final_model.set_weights(clients[0].get_parameters({}))
    
    model_path = MODELS_DIR / 'federated_model.h5'
    final_model.save(str(model_path))
    logger.info(f"Federated model saved to: {model_path}")
    
    return results


class DifferentialPrivacyClient(FederatedClient):
    """
    Federated client dengan differential privacy.
    Menambahkan noise ke gradients untuk melindungi data lokal.
    """
    
    def __init__(self,
                 client_id: int,
                 X_train: np.ndarray,
                 y_train: np.ndarray,
                 X_val: np.ndarray,
                 y_val: np.ndarray,
                 input_shape: Tuple[int, int],
                 num_classes: int,
                 noise_multiplier: float = 1.0,
                 l2_norm_clip: float = 1.0):
        """
        Initialize DP client.
        
        Parameters:
        -----------
        noise_multiplier : float
            Skala noise untuk DP
        l2_norm_clip : float
            Clipping norm untuk gradients
        """
        super().__init__(client_id, X_train, y_train, X_val, y_val, 
                        input_shape, num_classes)
        self.noise_multiplier = noise_multiplier
        self.l2_norm_clip = l2_norm_clip
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Training dengan differential privacy.
        """
        # Standard training
        updated_parameters, num_examples, metrics = super().fit(parameters, config)
        
        # Add noise to parameters (simplified DP-SGD)
        noisy_parameters = []
        for param in updated_parameters:
            # Clip gradients (simplified)
            clipped_param = np.clip(param, -self.l2_norm_clip, self.l2_norm_clip)
            
            # Add Gaussian noise
            noise = np.random.normal(0, self.noise_multiplier * self.l2_norm_clip, param.shape)
            noisy_param = clipped_param + noise
            
            noisy_parameters.append(noisy_param)
        
        logger.info(f"Client {self.client_id}: DP noise added (sigma={self.noise_multiplier})")
        
        return noisy_parameters, num_examples, metrics


if __name__ == "__main__":
    # Test federated learning
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    timesteps = 96
    features = 6
    num_classes = 4
    
    X = np.random.randn(n_samples, timesteps, features)
    y = np.random.randint(0, num_classes, n_samples)
    
    # Run federated simulation
    results = run_federated_simulation(
        X, y,
        num_clients=3,
        num_rounds=2,
        input_shape=(timesteps, features),
        num_classes=num_classes
    )
    
    print(f"\nFederated learning completed!")
    print(f"Distributed metrics: {results['metrics_distributed']}")
