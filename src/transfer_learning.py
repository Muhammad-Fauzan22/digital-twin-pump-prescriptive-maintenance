"""
transfer_learning.py
====================
Modul untuk transfer learning dan fine-tuning model pada data lokal pompa.
Mendukung: Fine-tuning dengan layer freezing, learning rate scheduling,
dan domain adaptation.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model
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
        OUTPUT_DIR,
        SENSOR_CONFIG
    )
    from .pretrain import load_pretrained_model, freeze_feature_extractor
    from .utils import create_sequences, calculate_metrics
except ImportError:
    from src.config import (
        LSTM_CONFIG,
        PRETRAIN_CONFIG,
        MODELS_DIR,
        OUTPUT_DIR,
        SENSOR_CONFIG
    )
    from src.pretrain import load_pretrained_model, freeze_feature_extractor
    from src.utils import create_sequences, calculate_metrics


logger = logging.getLogger(__name__)


def load_local_data(csv_path: str,
                   feature_cols: List[str],
                   target_col: str = 'condition',
                   lookback: int = 96) -> Tuple[np.ndarray, np.ndarray, StandardScaler, LabelEncoder]:
    """
    Memuat dan preprocess data lokal pompa.
    
    Parameters:
    -----------
    csv_path : str
        Path ke file CSV data lokal
    feature_cols : list
        Kolom fitur yang digunakan
    target_col : str
        Kolom target/label
    lookback : int
        Window size untuk sequence
        
    Returns:
    --------
    X : np.ndarray
        Features array
    y : np.ndarray
        Target array
    scaler : StandardScaler
        Fitted scaler
    label_encoder : LabelEncoder
        Fitted label encoder
    """
    logger.info(f"Loading local data from: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} samples")
    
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


def fine_tune_model(pretrained_model: Model,
                   X_train: np.ndarray,
                   y_train: np.ndarray,
                   X_val: np.ndarray,
                   y_val: np.ndarray,
                   config: Dict) -> Tuple[Model, Dict]:
    """
    Fine-tune model pre-trained pada data lokal.
    
    Parameters:
    -----------
    pretrained_model : tf.keras.Model
        Model yang telah di-pre-train
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
    X_val : np.ndarray
        Validation features
    y_val : np.ndarray
        Validation labels
    config : dict
        Konfigurasi fine-tuning
        
    Returns:
    --------
    model : tf.keras.Model
        Model yang telah di-fine-tune
    history : dict
        Training history
    """
    logger.info("Starting fine-tuning...")
    
    # Freeze feature extractor layers
    num_freeze = config.get('freeze_layers', 2)
    model = freeze_feature_extractor(pretrained_model, num_freeze)
    
    logger.info(f"Model compiled with learning rate: {config['fine_tune_lr']}")
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-8,
            verbose=1
        ),
        ModelCheckpoint(
            str(MODELS_DIR / 'finetuned_checkpoint.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train
    logger.info(f"Fine-tuning for max {config['fine_tune_epochs']} epochs...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['fine_tune_epochs'],
        batch_size=config['fine_tune_batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model_path = MODELS_DIR / 'lstm_model.h5'
    model.save(str(model_path))
    logger.info(f"Fine-tuned model saved to: {model_path}")
    
    # Evaluate
    train_metrics = model.evaluate(X_train, y_train, verbose=0)
    val_metrics = model.evaluate(X_val, y_val, verbose=0)
    
    logger.info(f"Final - Train accuracy: {train_metrics[1]:.4f}, Val accuracy: {val_metrics[1]:.4f}")
    
    return model, history.history


def progressive_unfreeze_finetune(pretrained_model: Model,
                                 X_train: np.ndarray,
                                 y_train: np.ndarray,
                                 X_val: np.ndarray,
                                 y_val: np.ndarray,
                                 config: Dict) -> Tuple[Model, Dict]:
    """
    Progressive fine-tuning: mulai dengan banyak layer frozen,
    kemudian unfreeze layer by layer.
    
    Parameters:
    -----------
    pretrained_model : tf.keras.Model
        Model pre-trained
    X_train, y_train : np.ndarray
        Training data
    X_val, y_val : np.ndarray
        Validation data
    config : dict
        Konfigurasi
        
    Returns:
    --------
    model : tf.keras.Model
        Model hasil fine-tune
    history : dict
        Combined training history
    """
    logger.info("Starting progressive fine-tuning...")
    
    combined_history = {
        'loss': [],
        'accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    # Stage 1: Freeze all but last layer
    logger.info("Stage 1: Training with all but last layer frozen...")
    for layer in pretrained_model.layers[:-1]:
        layer.trainable = False
    
    pretrained_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['fine_tune_lr'] * 10),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history1 = pretrained_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['fine_tune_epochs'] // 3,
        batch_size=config['fine_tune_batch_size'],
        verbose=1
    )
    
    for key in combined_history:
        if key in history1.history:
            combined_history[key].extend(history1.history[key])
    
    # Stage 2: Unfreeze LSTM layers
    logger.info("Stage 2: Unfreezing LSTM layers...")
    for layer in pretrained_model.layers:
        if 'lstm' in layer.name.lower():
            layer.trainable = True
    
    pretrained_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['fine_tune_lr']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = pretrained_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['fine_tune_epochs'] // 3,
        batch_size=config['fine_tune_batch_size'],
        verbose=1
    )
    
    for key in combined_history:
        if key in history2.history:
            combined_history[key].extend(history2.history[key])
    
    # Stage 3: Unfreeze all layers
    logger.info("Stage 3: Unfreezing all layers...")
    for layer in pretrained_model.layers:
        layer.trainable = True
    
    pretrained_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['fine_tune_lr'] / 10),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history3 = pretrained_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['fine_tune_epochs'] // 3,
        batch_size=config['fine_tune_batch_size'],
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=1
    )
    
    for key in combined_history:
        if key in history3.history:
            combined_history[key].extend(history3.history[key])
    
    # Save final model
    model_path = MODELS_DIR / 'lstm_model_progressive.h5'
    pretrained_model.save(str(model_path))
    logger.info(f"Progressive fine-tuned model saved to: {model_path}")
    
    return pretrained_model, combined_history


def run_transfer_learning_pipeline(
    local_csv: str = None,
    pretrained_path: str = None,
    feature_cols: List[str] = None,
    progressive: bool = False
) -> Tuple[Model, Dict]:
    """
    Pipeline lengkap untuk transfer learning.
    
    Parameters:
    -----------
    local_csv : str
        Path ke data lokal (default: output/sensor_data.csv)
    pretrained_path : str
        Path ke model pre-trained (default: dari config)
    feature_cols : list
        List fitur (default: dari SENSOR_CONFIG)
    progressive : bool
        Gunakan progressive unfreezing
        
    Returns:
    --------
    model : tf.keras.Model
        Model yang telah di-fine-tune
    info : dict
        Informasi training
    """
    if local_csv is None:
        local_csv = str(OUTPUT_DIR / 'sensor_data.csv')
    
    if pretrained_path is None:
        pretrained_path = PRETRAIN_CONFIG['model_save_path']
    
    if feature_cols is None:
        feature_cols = SENSOR_CONFIG['features']
    
    logger.info(f"Starting transfer learning pipeline...")
    logger.info(f"Local data: {local_csv}")
    logger.info(f"Pre-trained model: {pretrained_path}")
    
    # Load pre-trained model
    pretrained_model = load_pretrained_model(pretrained_path)
    if pretrained_model is None:
        logger.error("Failed to load pre-trained model!")
        return None, {}
    
    # Load local data
    target_col = 'condition'
    X, y, scaler, label_encoder = load_local_data(
        local_csv, feature_cols, target_col, LSTM_CONFIG['lookback']
    )
    
    # Save preprocessing objects
    joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
    joblib.dump(label_encoder, MODELS_DIR / 'label_encoder.pkl')
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fine-tune
    if progressive:
        model, history = progressive_unfreeze_finetune(
            pretrained_model, X_train, y_train, X_val, y_val, PRETRAIN_CONFIG
        )
    else:
        model, history = fine_tune_model(
            pretrained_model, X_train, y_train, X_val, y_val, PRETRAIN_CONFIG
        )
    
    # Evaluate on test set
    test_metrics = model.evaluate(X_val, y_val, verbose=0)
    
    info = {
        'local_data': local_csv,
        'pretrained_model': pretrained_path,
        'total_samples': len(X),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'num_classes': len(label_encoder.classes_),
        'classes': list(label_encoder.classes_),
        'final_val_accuracy': test_metrics[1],
        'history': history,
        'model_path': str(MODELS_DIR / 'lstm_model.h5')
    }
    
    logger.info(f"Transfer learning completed!")
    logger.info(f"Final validation accuracy: {test_metrics[1]:.4f}")
    
    return model, info


def adapt_model_to_new_conditions(
    model: Model,
    new_data_csv: str,
    feature_cols: List[str],
    adaptation_epochs: int = 10
) -> Model:
    """
    Adaptasi cepat model ke kondisi baru (online learning).
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model yang sudah di-fine-tune
    new_data_csv : str
        Path ke data baru
    feature_cols : list
        Kolom fitur
    adaptation_epochs : int
        Jumlah epoch untuk adaptasi
        
    Returns:
    --------
    model : tf.keras.Model
        Model yang telah di-adaptasi
    """
    logger.info(f"Adapting model to new data: {new_data_csv}")
    
    # Load new data
    X, y, _, _ = load_local_data(new_data_csv, feature_cols, lookback=LSTM_CONFIG['lookback'])
    
    # Use very low learning rate for adaptation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Quick adaptation
    model.fit(X, y, epochs=adaptation_epochs, batch_size=16, verbose=1)
    
    logger.info("Model adaptation completed")
    
    return model


if __name__ == "__main__":
    # Test transfer learning
    logging.basicConfig(level=logging.INFO)
    
    model, info = run_transfer_learning_pipeline()
    
    print(f"\nTransfer learning completed!")
    print(f"Model saved to: {info['model_path']}")
    print(f"Validation accuracy: {info['final_val_accuracy']:.4f}")
