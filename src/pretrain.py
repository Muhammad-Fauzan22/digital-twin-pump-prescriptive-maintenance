"""
pretrain.py
===========
Modul untuk pre-training model LSTM pada dataset publik.
Mendukung: CWRU, Paderborn, NASA C-MAPSS, AI4I
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from typing import Tuple, Dict, List, Optional
import logging
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

try:
    from .config import (
        LSTM_CONFIG, 
        PRETRAIN_CONFIG, 
        MODELS_DIR,
        SENSOR_CONFIG
    )
    from .dataset_loader import DatasetLoader
    from .utils import create_sequences, calculate_metrics
except ImportError:
    from src.config import (
        LSTM_CONFIG, 
        PRETRAIN_CONFIG, 
        MODELS_DIR,
        SENSOR_CONFIG
    )
    from src.dataset_loader import DatasetLoader
    from src.utils import create_sequences, calculate_metrics


logger = logging.getLogger(__name__)


def build_base_lstm(input_shape: Tuple[int, int], 
                    num_classes: int = 4,
                    units1: int = 64, 
                    units2: int = 32,
                    dropout: float = 0.3, 
                    bidirectional: bool = True,
                    dense_units: int = 16) -> Model:
    """
    Membangun arsitektur LSTM dasar untuk pre-training.
    
    Parameters:
    -----------
    input_shape : tuple
        Shape input (timesteps, features)
    num_classes : int
        Jumlah kelas output
    units1 : int
        Unit LSTM layer pertama
    units2 : int
        Unit LSTM layer kedua
    dropout : float
        Dropout rate
    bidirectional : bool
        Gunakan Bidirectional LSTM
    dense_units : int
        Unit dense layer sebelum output
        
    Returns:
    --------
    model : tf.keras.Model
        Model LSTM yang telah dikompilasi
    """
    logger.info(f"Building base LSTM model: input_shape={input_shape}, classes={num_classes}")
    
    model = Sequential()
    
    # First LSTM layer
    if bidirectional:
        model.add(layers.Bidirectional(
            layers.LSTM(units1, return_sequences=True),
            input_shape=input_shape
        ))
    else:
        model.add(layers.LSTM(units1, return_sequences=True, input_shape=input_shape))
    
    model.add(layers.Dropout(dropout))
    
    # Second LSTM layer
    model.add(layers.LSTM(units2, return_sequences=False))
    model.add(layers.Dropout(dropout))
    
    # Dense layers
    model.add(layers.Dense(dense_units, activation='relu'))
    model.add(layers.BatchNormalization())
    
    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PRETRAIN_CONFIG['pretrain_lr']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Model built with {model.count_params()} parameters")
    
    return model


def preprocess_public_data(df: pd.DataFrame,
                           feature_cols: List[str],
                           target_col: str,
                           lookback: int = 96) -> Tuple[np.ndarray, np.ndarray, StandardScaler, LabelEncoder]:
    """
    Preprocess public dataset untuk training.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame dengan data publik
    feature_cols : list
        Kolom fitur yang digunakan
    target_col : str
        Kolom target/label
    lookback : int
        Window size untuk sequence
        
    Returns:
    --------
    X : np.ndarray
        Features array (samples, timesteps, features)
    y : np.ndarray
        Target array
    scaler : StandardScaler
        Fitted scaler
    label_encoder : LabelEncoder
        Fitted label encoder
    """
    logger.info(f"Preprocessing data: {len(df)} samples, features={feature_cols}")
    
    # Handle missing values
    df = df.dropna(subset=feature_cols + [target_col])
    
    # Extract features and target
    X_raw = df[feature_cols].values
    y_raw = df[target_col].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    
    logger.info(f"Classes: {label_encoder.classes_}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # Create sequences
    X, y = create_sequences(X_scaled, y_encoded, lookback)
    
    logger.info(f"Created sequences: X shape={X.shape}, y shape={y.shape}")
    
    return X, y, scaler, label_encoder


def pretrain_on_public(model: Model,
                      public_data: pd.DataFrame,
                      feature_cols: List[str],
                      target_col: str,
                      config: Dict) -> Tuple[Model, Dict]:
    """
    Melatih model pada dataset publik.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model yang akan di-pre-train
    public_data : pd.DataFrame
        Dataset publik gabungan
    feature_cols : list
        Kolom fitur
    target_col : str
        Kolom target
    config : dict
        Konfigurasi training
        
    Returns:
    --------
    model : tf.keras.Model
        Model yang telah di-pre-train
    history : dict
        Training history
    """
    logger.info("Starting pre-training on public datasets...")
    
    # Preprocess data
    X, y, scaler, label_encoder = preprocess_public_data(
        public_data, feature_cols, target_col, config['lookback']
    )
    
    # Save preprocessing objects
    joblib.dump(scaler, MODELS_DIR / 'pretrain_scaler.pkl')
    joblib.dump(label_encoder, MODELS_DIR / 'pretrain_label_encoder.pkl')
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=config.get('validation_split', 0.2), 
        random_state=42, stratify=y
    )
    
    logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config.get('early_stopping_patience', 10),
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    if config.get('model_checkpoint', True):
        checkpoint_path = MODELS_DIR / 'pretrained_checkpoint.h5'
        callbacks.append(ModelCheckpoint(
            str(checkpoint_path),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ))
    
    # Train model
    logger.info(f"Training for max {config['pretrain_epochs']} epochs...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['pretrain_epochs'],
        batch_size=config['pretrain_batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model_path = MODELS_DIR / 'pretrained.h5'
    model.save(str(model_path))
    logger.info(f"Pre-trained model saved to: {model_path}")
    
    # Evaluate
    train_metrics = model.evaluate(X_train, y_train, verbose=0)
    val_metrics = model.evaluate(X_val, y_val, verbose=0)
    
    logger.info(f"Final - Train accuracy: {train_metrics[1]:.4f}, Val accuracy: {val_metrics[1]:.4f}")
    
    return model, history.history


def freeze_feature_extractor(model: Model, 
                             num_layers_to_freeze: int = 2) -> Model:
    """
    Membekukan lapisan awal (feature extractor) untuk fine-tuning.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model yang akan di-modify
    num_layers_to_freeze : int
        Jumlah lapisan awal yang dibekukan
        
    Returns:
    --------
    model : tf.keras.Model
        Model dengan layer yang dibekukan
    """
    logger.info(f"Freezing first {num_layers_to_freeze} layers...")
    
    for i, layer in enumerate(model.layers):
        if i < num_layers_to_freeze:
            layer.trainable = False
            logger.info(f"  Frozen: {layer.name}")
        else:
            layer.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PRETRAIN_CONFIG['fine_tune_lr']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def run_pretraining_pipeline(dataset_names: List[str] = None,
                            custom_features: List[str] = None) -> Tuple[Model, Dict]:
    """
    Pipeline lengkap untuk pre-training.
    
    Parameters:
    -----------
    dataset_names : list
        List dataset yang digunakan (default dari config)
    custom_features : list
        List fitur custom (default: auto-detect)
        
    Returns:
    --------
    model : tf.keras.Model
        Model yang telah di-pre-train
    info : dict
        Informasi training
    """
    if dataset_names is None:
        dataset_names = PRETRAIN_CONFIG['datasets']
    
    logger.info(f"Starting pre-training pipeline with datasets: {dataset_names}")
    
    # Load datasets
    loader = DatasetLoader()
    loader.download_all()
    
    public_df = loader.get_unified_dataset(dataset_names)
    
    if len(public_df) == 0:
        logger.error("No public data loaded!")
        return None, {}
    
    # Auto-detect features if not specified
    if custom_features is None:
        # Use numeric columns excluding certain ones
        exclude_cols = ['unit', 'cycle', 'rul', 'udi', 'product_id', 'dataset_source', 
                       'data_type', 'filename', 'synthetic']
        numeric_cols = public_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    else:
        feature_cols = custom_features
    
    # Determine target column
    if 'fault_type' in public_df.columns:
        target_col = 'fault_type'
    elif 'condition' in public_df.columns:
        target_col = 'condition'
    elif 'machine_failure' in public_df.columns:
        target_col = 'machine_failure'
    else:
        # Create synthetic target based on RUL or other metrics
        public_df['target'] = (public_df.get('rul', 0) < 50).astype(int)
        target_col = 'target'
    
    logger.info(f"Using features: {feature_cols}")
    logger.info(f"Using target: {target_col}")
    
    # Build model
    num_classes = public_df[target_col].nunique()
    model = build_base_lstm(
        input_shape=(LSTM_CONFIG['lookback'], len(feature_cols)),
        num_classes=num_classes
    )
    
    # Pre-train
    model, history = pretrain_on_public(
        model, public_df, feature_cols, target_col, PRETRAIN_CONFIG
    )
    
    info = {
        'datasets': dataset_names,
        'total_samples': len(public_df),
        'features': feature_cols,
        'target': target_col,
        'num_classes': num_classes,
        'history': history,
        'model_path': str(MODELS_DIR / 'pretrained.h5')
    }
    
    return model, info


def load_pretrained_model(model_path: str = None) -> Optional[Model]:
    """
    Load pre-trained model dari disk.
    
    Parameters:
    -----------
    model_path : str
        Path ke model (default: dari config)
        
    Returns:
    --------
    model : tf.keras.Model
        Loaded model atau None jika gagal
    """
    if model_path is None:
        model_path = PRETRAIN_CONFIG['model_save_path']
    
    try:
        model = tf.keras.models.load_model(model_path)
        logger.info(f"Loaded pre-trained model from: {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return None


if __name__ == "__main__":
    # Test pre-training
    logging.basicConfig(level=logging.INFO)
    
    model, info = run_pretraining_pipeline(['nasa_cmapss', 'ai4i'])
    
    print(f"\nPre-training completed!")
    print(f"Model saved to: {info['model_path']}")
    print(f"Total samples: {info['total_samples']}")
    print(f"Number of classes: {info['num_classes']}")
