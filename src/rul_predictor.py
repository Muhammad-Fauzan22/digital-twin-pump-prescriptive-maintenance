"""
rul_predictor.py
================
Remaining Useful Life (RUL) Prediction module dengan multi-task learning.
Mem预测剩余使用寿命 untuk komponen pompa.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Sequential
from typing import Tuple, Dict, List, Optional
import logging
from dataclasses import dataclass
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RULPrediction:
    """Struktur hasil prediksi RUL."""
    rul_cycles: float
    confidence_lower: float
    confidence_upper: float
    probability_failure: float
    health_indicator: float
    degradation_stage: str  # healthy, warning, critical


class RULEncoder:
    """
    RUL Encoder dengan piecewise degradation model.
    Menggunakan max life model dan linear degradation.
    """
    
    def __init__(self, 
                 max_rul: int = 125,
                 degradation_start: int = 95):
        """
        Inisialisasi RUL encoder.
        
        Parameters:
        -----------
        max_rul : int
            Maximum RUL cycles (untuk normalization)
        degradation_start : int
            Cycle dimana degradation dimulai
        """
        self.max_rul = max_rul
        self.degradation_start = degradation_start
        
        logger.info(f"[RUL] Encoder initialized: max_rul={max_rul}")
    
    def encode(self, rul: np.ndarray) -> np.ndarray:
        """
        Encode RUL ke format model.
        Menggunakan piecewise linear: healthy=max, then linearly decreasing.
        
        Parameters:
        -----------
        rul : np.ndarray
            Actual RUL values
            
        Returns:
        --------
        encoded : np.ndarray
            Encoded RUL values
        """
        encoded = np.minimum(rul, self.max_rul)
        
        # Apply piecewise: healthy until degradation_start
        encoded = np.where(
            encoded > self.degradation_start,
            self.max_rul,
            encoded
        )
        
        return encoded.astype(np.float32)
    
    def decode(self, encoded: np.ndarray) -> np.ndarray:
        """
        Decode predictions back to actual RUL.
        
        Parameters:
        -----------
        encoded : np.ndarray
            Encoded predictions
            
        Returns:
        --------
        rul : np.ndarray
            Actual RUL values
        """
        return np.clip(encoded, 0, self.max_rul).astype(np.int32)


class MultiTaskRULModel(Model):
    """
    Multi-task learning model untuk:
    1. RUL regression
    2. Health stage classification
    3. Failure probability estimation
    """
    
    def __init__(self,
                 input_dim: int,
                 max_rul: int = 125,
                 **kwargs):
        """
        Inisialisasi multi-task RUL model.
        
        Parameters:
        -----------
        input_dim : int
            Jumlah fitur input
        max_rul : int
            Maximum RUL untuk normalization
        """
        super(MultiTaskRULModel, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.max_rul = max_rul
        
        # Shared feature extractor
        self.shared_layers = Sequential([
            layers.Dense(128, activation='relu', input_shape=(input_dim,)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
        ], name='shared_features')
        
        # Task-specific heads
        # 1. RUL regression
        self.rul_head = Sequential([
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='linear')  # Output: RUL in cycles
        ], name='rul_head')
        
        # 2. Health stage classification (3 stages)
        self.stage_head = Sequential([
            layers.Dense(16, activation='relu'),
            layers.Dense(3, activation='softmax')  # healthy, warning, critical
        ], name='stage_head')
        
        # 3. Failure probability (for next N cycles)
        self.failure_head = Sequential([
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')  # Probability of failure
        ], name='failure_head')
        
        logger.info(f"[RUL] Multi-task model initialized: {input_dim} inputs")
    
    def call(self, inputs, training=None):
        """
        Forward pass untuk semua tasks.
        
        Parameters:
        -----------
        inputs : tf.Tensor
            Input features
        training : bool
            Training mode
            
        Returns:
        --------
        outputs : dict
            Dictionary dengan semua predictions
        """
        # Shared features
        shared_features = self.shared_layers(inputs, training=training)
        
        # Task outputs
        rul_output = self.rul_head(shared_features, training=training)
        stage_output = self.stage_head(shared_features, training=training)
        failure_output = self.failure_head(shared_features, training=training)
        
        # Scale RUL to max_rul
        rul_output = rul_output * self.max_rul
        
        return {
            'rul': rul_output,
            'stage': stage_output,
            'failure_probability': failure_output
        }


def build_rul_model(input_dim: int,
                   max_rul: int = 125) -> MultiTaskRULModel:
    """
    Build RUL prediction model.
    
    Parameters:
    -----------
    input_dim : int
        Jumlah fitur input
    max_rul : int
        Maximum RUL
        
    Returns:
    --------
    model : MultiTaskRULModel
        Model
    """
    model = MultiTaskRULModel(input_dim=input_dim, max_rul=max_rul)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss={
            'rul': 'mse',
            'stage': 'sparse_categorical_crossentropy',
            'failure_probability': 'binary_crossentropy'
        },
        loss_weights={
            'rul': 1.0,
            'stage': 0.5,
            'failure_probability': 0.5
        },
        metrics={
            'rul': ['mae'],
            'stage': ['accuracy'],
            'failure_probability': ['accuracy']
        }
    )
    
    return model


class RULPredictor:
    """
    Main RUL predictor class yang mengorbinasikan model dengan preprocessing.
    """
    
    def __init__(self,
                 model: Optional[Model] = None,
                 scaler: Optional[object] = None,
                 max_rul: int = 125):
        """
        Inisialisasi RUL predictor.
        
        Parameters:
        -----------
        model : Model
            Trained model
        scaler : StandardScaler
            Fitted scaler untuk preprocessing
        max_rul : int
            Maximum RUL
        """
        self.model = model
        self.scaler = scaler
        self.max_rul = max_rul
        self.encoder = RULEncoder(max_rul=max_rul)
        
        if model is None:
            logger.info("[RUL] No model provided, using default")
    
    def create_training_data(self, 
                           df: pd.DataFrame,
                           rul_col: str = 'rul',
                           feature_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, Dict]:
        """
        Create training data dengan multiple targets.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data dengan RUL dan features
        rul_col : str
            Nama kolom RUL
        feature_cols : list
            List feature columns
            
        Returns:
        --------
        X : np.ndarray
            Features
        targets : dict
            Dictionary dengan targets untuk masing-masing task
        """
        if feature_cols is None:
            # Auto-detect numeric columns
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if rul_col in feature_cols:
                feature_cols.remove(rul_col)
        
        # Features
        X = df[feature_cols].values
        
        # Encode RUL
        rul_raw = df[rul_col].values
        rul_encoded = self.encoder.encode(rul_raw)
        
        # Create stage labels
        stages = np.zeros(len(rul_raw), dtype=np.int32)
        stages[rul_raw > 95] = 0  # healthy
        stages[(rul_raw > 50) & (rul_raw <= 95)] = 1  # warning
        stages[rul_raw <= 50] = 2  # critical
        
        # Failure probability (1 when rul < 10)
        failure_prob = (rul_raw < 10).astype(np.float32)
        
        targets = {
            'rul': rul_encoded,
            'stage': stages,
            'failure_probability': failure_prob
        }
        
        logger.info(f"[RUL] Training data: {len(X)} samples, {len(feature_cols)} features")
        
        return X, targets
    
    def predict(self, X: np.ndarray) -> List[RULPrediction]:
        """
        Predict RUL untuk input samples.
        
        Parameters:
        -----------
        X : np.ndarray
            Features (single sample atau batch)
            
        Returns:
        --------
        predictions : list of RULPrediction
            Predictions
        """
        # Preprocess
        if self.scaler:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        # Predict
        outputs = self.model.predict(X_scaled, verbose=0)
        
        # Decode predictions
        predictions = []
        n_samples = len(outputs['rul'])
        
        for i in range(n_samples):
            rul_raw = outputs['rul'][i, 0]
            rul = self.encoder.decode(np.array([rul_raw]))[0]
            
            # Stage from probabilities
            stage_probs = outputs['stage'][i]
            stage_idx = np.argmax(stage_probs)
            stage_names = ['healthy', 'warning', 'critical']
            stage = stage_names[stage_idx]
            
            # Failure probability
            failure_prob = outputs['failure_probability'][i, 0]
            
            # Health indicator (inverse of RUL, normalized)
            health = 1.0 - (rul / self.max_rul)
            health = np.clip(health, 0, 1)
            
            # Confidence intervals (simplified)
            confidence = 0.2 * self.max_rul  # ±10% of max RUL
            
            pred = RULPrediction(
                rul_cycles=int(rul),
                confidence_lower=max(0, rul - confidence),
                confidence_upper=min(self.max_rul, rul + confidence),
                probability_failure=float(failure_prob),
                health_indicator=float(health),
                degradation_stage=stage
            )
            predictions.append(pred)
        
        return predictions
    
    def predict_single(self, features: Dict) -> RULPrediction:
        """
        Predict RUL untuk single sample.
        
        Parameters:
        -----------
        features : dict
            Feature values
            
        Returns:
        --------
        prediction : RULPrediction
            Prediction
        """
        # Convert to array
        X = np.array([[
            features.get('vibration_rms', 0),
            features.get('temperature', 0),
            features.get('pressure', 0),
            features.get('flow_rate', 0),
            features.get('current', 0),
            features.get('efficiency', 0),
            features.get('npsh_margin', 0),
        ]])
        
        return self.predict(X)[0]


def train_rul_model(X: np.ndarray,
                   targets: Dict[str, np.ndarray],
                   input_dim: int,
                   max_rul: int = 125,
                   epochs: int = 50,
                   batch_size: int = 32,
                   validation_split: float = 0.2) -> Tuple[Model, Dict]:
    """
    Train RUL prediction model.
    
    Parameters:
    -----------
    X : np.ndarray
        Features
    targets : dict
        Targets untuk masing-masing task
    input_dim : int
        Jumlah fitur
    max_rul : int
        Maximum RUL
    epochs, batch_size : int
        Training parameters
    validation_split : float
        Validation split ratio
        
    Returns:
    --------
    model : Model
        Trained model
    history : dict
        Training history
    """
    logger.info("=" * 60)
    logger.info("TRAINING RUL MODEL")
    logger.info("=" * 60)
    
    # Scale features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Build model
    model = build_rul_model(input_dim, max_rul)
    
    # Train
    history = model.fit(
        X_scaled, targets,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1
    )
    
    info = {
        'model': model,
        'scaler': scaler,
        'max_rul': max_rul,
        'input_dim': input_dim,
        'history': history.history
    }
    
    logger.info("RUL model training completed!")
    
    return model, info


def generate_rul_data(n_samples: int = 1000,
                      n_features: int = 7,
                      seed: int = 42) -> Tuple[np.ndarray, Dict]:
    """
    Generate synthetic RUL training data.
    
    Parameters:
    -----------
    n_samples : int
        Jumlah sampel
    n_features : int
        Jumlah fitur
    seed : int
        Random seed
        
    Returns:
    --------
    X : np.ndarray
        Features
    targets : dict
        Targets
    """
    np.random.seed(seed)
    
    # Generate RUL values (decreasing trend)
    rul = np.random.randint(0, 125, n_samples).astype(np.float32)
    
    # Generate features yang berkorelasi dengan RUL
    # Lower RUL = Higher vibration, lower efficiency, etc.
    features = []
    
    # Vibration (increases as RUL decreases)
    vibration = 2 + (125 - rul) / 125 * 8 + np.random.normal(0, 0.5, n_samples)
    features.append(vibration)
    
    # Temperature (increases as RUL decreases)
    temperature = 40 + (125 - rul) / 125 * 40 + np.random.normal(0, 2, n_samples)
    features.append(temperature)
    
    # Pressure (slight decrease with RUL)
    pressure = 5 - (125 - rul) / 125 * 1 + np.random.normal(0, 0.2, n_samples)
    features.append(pressure)
    
    # Flow rate
    flow_rate = 100 + np.random.normal(0, 5, n_samples)
    features.append(flow_rate)
    
    # Current
    current = 25 + (125 - rul) / 125 * 10 + np.random.normal(0, 1, n_samples)
    features.append(current)
    
    # Efficiency (decreases as RUL decreases)
    efficiency = 85 - (125 - rul) / 125 * 20 + np.random.normal(0, 2, n_samples)
    features.append(efficiency)
    
    # NPSH margin (decreases as RUL decreases)
    npsh = 5 - (125 - rul) / 125 * 3 + np.random.normal(0, 0.3, n_samples)
    features.append(npsh)
    
    X = np.column_stack(features)
    
    # Create targets
    rul_encoded = np.minimum(rul, 125)
    rul_encoded = np.where(rul_encoded > 95, 125, rul_encoded)
    
    stages = np.zeros(n_samples, dtype=np.int32)
    stages[rul > 95] = 0  # healthy
    stages[(rul > 50) & (rul <= 95)] = 1  # warning
    stages[rul <= 50] = 2  # critical
    
    failure_prob = (rul < 10).astype(np.float32)
    
    targets = {
        'rul': rul_encoded,
        'stage': stages,
        'failure_probability': failure_prob
    }
    
    return X, targets


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Generate data
    X, targets = generate_rul_data(n_samples=2000)
    
    # Train
    model, info = train_rul_model(
        X, targets,
        input_dim=7,
        max_rul=125,
        epochs=20
    )
    
    # Test prediction
    predictor = RULPredictor(model=model, scaler=info['scaler'], max_rul=125)
    
    # Test samples
    test_features = {
        'vibration_rms': 4.5,
        'temperature': 55,
        'pressure': 4.8,
        'flow_rate': 98,
        'current': 30,
        'efficiency': 75,
        'npsh_margin': 3.5
    }
    
    pred = predictor.predict_single(test_features)
    
    print("\n" + "=" * 40)
    print("RUL PREDICTION RESULT")
    print("=" * 40)
    print(f"RUL: {pred.rul_cycles} cycles")
    print(f"Confidence: [{pred.confidence_lower:.0f}, {pred.confidence_upper:.0f}]")
    print(f"Failure Probability: {pred.probability_failure:.2%}")
    print(f"Health Indicator: {pred.health_indicator:.2%}")
    print(f"Degradation Stage: {pred.degradation_stage}")
    print("=" * 40)
