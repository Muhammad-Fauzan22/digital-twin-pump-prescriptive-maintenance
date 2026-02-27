"""
lstm_model.py
=============
Modul untuk arsitektur dan training model LSTM.
Mendukung: LSTM, Bidirectional LSTM, Attention, dan model hybrid.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from typing import Tuple, Dict, List, Optional, Union
import logging
import json
from pathlib import Path
import joblib

try:
    from .config import LSTM_CONFIG, MODELS_DIR, OUTPUT_DIR, SENSOR_CONFIG
    from .utils import create_sequences, calculate_metrics, plot_training_history
except ImportError:
    from src.config import LSTM_CONFIG, MODELS_DIR, OUTPUT_DIR, SENSOR_CONFIG
    from src.utils import create_sequences, calculate_metrics, plot_training_history


logger = logging.getLogger(__name__)


def build_lstm_model(input_shape: Tuple[int, int],
                     num_classes: int = 4,
                     config: Dict = None) -> Model:
    """
    Membangun model LSTM untuk klasifikasi kondisi pompa.
    
    Parameters:
    -----------
    input_shape : tuple
        Shape input (timesteps, features)
    num_classes : int
        Jumlah kelas output
    config : dict
        Konfigurasi model (default dari LSTM_CONFIG)
        
    Returns:
    --------
    model : tf.keras.Model
        Model LSTM yang telah dikompilasi
    """
    if config is None:
        config = LSTM_CONFIG
    
    logger.info(f"Building LSTM model: input_shape={input_shape}, classes={num_classes}")
    
    model = Sequential()
    
    # First LSTM layer
    if config.get('bidirectional', True):
        model.add(layers.Bidirectional(
            layers.LSTM(config['lstm_units_1'], 
                     return_sequences=True,
                     kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            input_shape=input_shape
        ))
    else:
        model.add(layers.LSTM(config['lstm_units_1'], 
                             return_sequences=True,
                             kernel_regularizer=tf.keras.regularizers.l2(0.001),
                             input_shape=input_shape))
    
    model.add(layers.Dropout(config['dropout']))
    model.add(layers.BatchNormalization())
    
    # Second LSTM layer
    model.add(layers.LSTM(config['lstm_units_2'], 
                         return_sequences=False,
                         kernel_regularizer=tf.keras.regularizers.l2(0.001)))
    model.add(layers.Dropout(config['dropout']))
    model.add(layers.BatchNormalization())
    
    # Dense layers
    model.add(layers.Dense(config.get('dense_units', 16), 
                          activation='relu',
                          kernel_regularizer=tf.keras.regularizers.l2(0.001)))
    model.add(layers.Dropout(config['dropout'] / 2))
    
    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    # Compile model
    learning_rate = config.get('learning_rate', 0.001)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy', 
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.F1Score(name='f1_score', average='weighted')]
    )
    
    logger.info(f"Model built successfully")
    logger.info(f"Total parameters: {model.count_params():,}")
    
    return model


def build_attention_lstm(input_shape: Tuple[int, int],
                         num_classes: int = 4,
                         config: Dict = None) -> Model:
    """
    Membangun model LSTM dengan Attention mechanism.
    
    Parameters:
    -----------
    input_shape : tuple
        Shape input (timesteps, features)
    num_classes : int
        Jumlah kelas output
    config : dict
        Konfigurasi model
        
    Returns:
    --------
    model : tf.keras.Model
        Model LSTM dengan Attention
    """
    if config is None:
        config = LSTM_CONFIG
    
    logger.info(f"Building Attention LSTM model")
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # LSTM layers
    if config.get('bidirectional', True):
        lstm_out = layers.Bidirectional(
            layers.LSTM(config['lstm_units_1'], 
                       return_sequences=True,
                       kernel_regularizer=tf.keras.regularizers.l2(0.001))
        )(inputs)
    else:
        lstm_out = layers.LSTM(config['lstm_units_1'], 
                              return_sequences=True,
                              kernel_regularizer=tf.keras.regularizers.l2(0.001))(inputs)
    
    lstm_out = layers.Dropout(config['dropout'])(lstm_out)
    lstm_out = layers.BatchNormalization()(lstm_out)
    
    # Second LSTM
    lstm_out = layers.LSTM(config['lstm_units_2'], 
                          return_sequences=True,
                          kernel_regularizer=tf.keras.regularizers.l2(0.001))(lstm_out)
    lstm_out = layers.Dropout(config['dropout'])(lstm_out)
    
    # Attention mechanism
    attention = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=config['lstm_units_2'] // 4
    )(lstm_out, lstm_out)
    
    # Global average pooling
    pooled = layers.GlobalAveragePooling1D()(attention)
    
    # Dense layers
    dense = layers.Dense(config.get('dense_units', 16), 
                        activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001))(pooled)
    dense = layers.Dropout(config['dropout'] / 2)(dense)
    
    # Output
    outputs = layers.Dense(num_classes, activation='softmax')(dense)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=config.get('learning_rate', 0.001)),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.F1Score(name='f1_score', average='weighted')]
    )
    
    logger.info(f"Attention LSTM model built: {model.count_params():,} parameters")
    
    return model


def build_cnn_lstm_hybrid(input_shape: Tuple[int, int],
                          num_classes: int = 4,
                          config: Dict = None) -> Model:
    """
    Membangun model hybrid CNN-LSTM untuk ekstraksi fitur spasial-temporal.
    
    Parameters:
    -----------
    input_shape : tuple
        Shape input (timesteps, features)
    num_classes : int
        Jumlah kelas output
    config : dict
        Konfigurasi model
        
    Returns:
    --------
    model : tf.keras.Model
        Model CNN-LSTM hybrid
    """
    if config is None:
        config = LSTM_CONFIG
    
    logger.info(f"Building CNN-LSTM hybrid model")
    
    inputs = layers.Input(shape=input_shape)
    
    # CNN layers for local feature extraction
    conv1 = layers.Conv1D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(2)(conv1)
    
    conv2 = layers.Conv1D(128, 3, activation='relu', padding='same')(conv1)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(2)(conv2)
    
    # LSTM layers for temporal modeling
    lstm1 = layers.LSTM(config['lstm_units_1'], 
                       return_sequences=True,
                       kernel_regularizer=tf.keras.regularizers.l2(0.001))(conv2)
    lstm1 = layers.Dropout(config['dropout'])(lstm1)
    
    lstm2 = layers.LSTM(config['lstm_units_2'], 
                       return_sequences=False,
                       kernel_regularizer=tf.keras.regularizers.l2(0.001))(lstm1)
    lstm2 = layers.Dropout(config['dropout'])(lstm2)
    
    # Dense layers
    dense = layers.Dense(config.get('dense_units', 16), 
                        activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(0.001))(lstm2)
    dense = layers.Dropout(config['dropout'] / 2)(dense)
    
    # Output
    outputs = layers.Dense(num_classes, activation='softmax')(dense)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=config.get('learning_rate', 0.001)),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.F1Score(name='f1_score', average='weighted')]
    )
    
    logger.info(f"CNN-LSTM hybrid model built: {model.count_params():,} parameters")
    
    return model


def train_model(model: Model,
                X_train: np.ndarray,
                y_train: np.ndarray,
                X_val: np.ndarray,
                y_val: np.ndarray,
                config: Dict = None,
                model_name: str = 'lstm_model') -> Tuple[Model, Dict]:
    """
    Training model dengan callbacks dan monitoring.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model yang akan dilatih
    X_train, y_train : np.ndarray
        Training data
    X_val, y_val : np.ndarray
        Validation data
    config : dict
        Konfigurasi training
    model_name : str
        Nama model untuk saving
        
    Returns:
    --------
    model : tf.keras.Model
        Model terbaik (dari checkpoint)
    history : dict
        Training history
    """
    if config is None:
        config = LSTM_CONFIG
    
    logger.info(f"Starting model training: {model_name}")
    logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
    
    # Calculate class weights untuk imbalanced data
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    logger.info(f"Class weights: {class_weight_dict}")
    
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
        ),
        ModelCheckpoint(
            str(MODELS_DIR / f'{model_name}_best.h5'),
            monitor='val_f1_score',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    ]
    
    # TensorBoard logging (optional)
    log_dir = OUTPUT_DIR / 'logs' / model_name
    log_dir.mkdir(parents=True, exist_ok=True)
    callbacks.append(TensorBoard(log_dir=str(log_dir), histogram_freq=1))
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    final_path = MODELS_DIR / f'{model_name}.h5'
    model.save(str(final_path))
    logger.info(f"Model saved to: {final_path}")
    
    # Evaluate on validation set
    val_metrics = model.evaluate(X_val, y_val, verbose=0)
    logger.info(f"Final validation metrics:")
    for name, value in zip(model.metrics_names, val_metrics):
        logger.info(f"  {name}: {value:.4f}")
    
    return model, history.history


def evaluate_model(model: Model,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   label_encoder=None) -> Dict:
    """
    Evaluasi model pada test set.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model yang dievaluasi
    X_test, y_test : np.ndarray
        Test data
    label_encoder : sklearn LabelEncoder
        Untuk decode labels
        
    Returns:
    --------
    results : dict
        Dictionary dengan metrik evaluasi
    """
    logger.info("Evaluating model on test set...")
    
    # Predictions
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    # Metrics
    accuracy = np.mean(y_pred == y_test)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Classification report
    if label_encoder is not None:
        target_names = label_encoder.classes_
    else:
        target_names = [f'Class_{i}' for i in range(len(np.unique(y_test)))]
    
    report = classification_report(y_test, y_pred, 
                                  target_names=target_names,
                                  output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    results = {
        'accuracy': accuracy,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'probabilities': y_pred_prob
    }
    
    logger.info(f"Test accuracy: {accuracy:.4f}")
    logger.info(f"Test F1-score: {f1:.4f}")
    
    return results


def predict_condition(model: Model,
                    X: np.ndarray,
                    label_encoder=None) -> Tuple[str, np.ndarray]:
    """
    Prediksi kondisi untuk input baru.
    
    Parameters:
    -----------
    model : tf.keras.Model
        Model terlatih
    X : np.ndarray
        Input sequence (1 sample atau batch)
    label_encoder : sklearn LabelEncoder
        Untuk decode label
        
    Returns:
    --------
    condition : str
        Prediksi kondisi (string)
    probabilities : np.ndarray
        Probabilitas untuk setiap kelas
    """
    # Ensure correct shape
    if len(X.shape) == 2:
        X = np.expand_dims(X, axis=0)
    
    # Predict
    probabilities = model.predict(X, verbose=0)[0]
    predicted_class = np.argmax(probabilities)
    
    # Decode label
    if label_encoder is not None:
        condition = label_encoder.inverse_transform([predicted_class])[0]
    else:
        condition = f'Class_{predicted_class}'
    
    return condition, probabilities


def load_model(model_path: str = None) -> Optional[Model]:
    """
    Load model dari disk.
    
    Parameters:
    -----------
    model_path : str
        Path ke model file (default: models/lstm_model.h5)
        
    Returns:
    --------
    model : tf.keras.Model
        Loaded model atau None jika gagal
    """
    if model_path is None:
        model_path = MODELS_DIR / 'lstm_model.h5'
    
    try:
        model = tf.keras.models.load_model(str(model_path))
        logger.info(f"Model loaded from: {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return None


def compare_models(X_test: np.ndarray,
                  y_test: np.ndarray,
                  model_names: List[str] = None) -> pd.DataFrame:
    """
    Bandingkan performa beberapa model.
    
    Parameters:
    -----------
    X_test, y_test : np.ndarray
        Test data
    model_names : list
        List nama model untuk dibandingkan
        
    Returns:
    --------
    comparison : pd.DataFrame
        DataFrame dengan perbandingan metrik
    """
    if model_names is None:
        model_names = ['lstm_model', 'attention_lstm', 'cnn_lstm']
    
    results = []
    
    for name in model_names:
        model_path = MODELS_DIR / f'{name}.h5'
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            continue
        
        model = load_model(str(model_path))
        if model is None:
            continue
        
        metrics = evaluate_model(model, X_test, y_test)
        results.append({
            'model': name,
            'accuracy': metrics['accuracy'],
            'f1_score': metrics['f1_score'],
        })
    
    comparison_df = pd.DataFrame(results)
    logger.info(f"\\nModel Comparison:")
    logger.info(comparison_df.to_string())
    
    return comparison_df


def main_training_pipeline(data_path: str = None,
                           model_type: str = 'lstm',
                           use_pretrained: bool = False) -> Tuple[Model, Dict]:
    """
    Pipeline training lengkap dari data ke model.
    
    Parameters:
    -----------
    data_path : str
        Path ke CSV data (default: output/sensor_data.csv)
    model_type : str
        'lstm', 'attention', atau 'cnn_lstm'
    use_pretrained : bool
        Gunakan model pre-trained sebagai starting point
        
    Returns:
    --------
    model : tf.keras.Model
        Model terlatih
    info : dict
        Informasi training dan evaluasi
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    
    if data_path is None:
        data_path = OUTPUT_DIR / 'sensor_data.csv'
    
    logger.info("=" * 60)
    logger.info("LSTM MODEL TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Load data
    logger.info(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    # Preprocess
    feature_cols = SENSOR_CONFIG['features']
    target_col = 'condition'
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col])
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    
    # Create sequences
    lookback = LSTM_CONFIG['lookback']
    X, y_seq = create_sequences(X_scaled, y, lookback)
    
    logger.info(f"Created sequences: X shape={X.shape}, y shape={y_seq.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_seq, test_size=0.2, random_state=42, stratify=y_seq
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Build model
    input_shape = (X.shape[1], X.shape[2])
    num_classes = len(label_encoder.classes_)
    
    if model_type == 'lstm':
        model = build_lstm_model(input_shape, num_classes)
    elif model_type == 'attention':
        model = build_attention_lstm(input_shape, num_classes)
    elif model_type == 'cnn_lstm':
        model = build_cnn_lstm_hybrid(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Load pretrained weights if requested
    if use_pretrained:
        pretrained_path = MODELS_DIR / 'pretrained.h5'
        if pretrained_path.exists():
            logger.info(f"Loading pretrained weights from: {pretrained_path}")
            pretrained_model = tf.keras.models.load_model(str(pretrained_path))
            # Transfer weights (first few layers)
            for i, layer in enumerate(model.layers[:4]):
                if i < len(pretrained_model.layers):
                    try:
                        layer.set_weights(pretrained_model.layers[i].get_weights())
                        logger.info(f"Transferred weights for layer: {layer.name}")
                    except:
                        logger.warning(f"Could not transfer weights for layer: {layer.name}")
    
    # Train
    model, history = train_model(model, X_train, y_train, X_val, y_val, 
                                model_name=model_type)
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, label_encoder)
    
    # Save preprocessing objects
    joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
    joblib.dump(label_encoder, MODELS_DIR / 'label_encoder.pkl')
    
    # Save training info
    info = {
        'model_type': model_type,
        'input_shape': input_shape,
        'num_classes': num_classes,
        'classes': list(label_encoder.classes_),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'test_accuracy': results['accuracy'],
        'test_f1': results['f1_score'],
        'history': history,
        'model_path': str(MODELS_DIR / f'{model_type}.h5')
    }
    
    info_path = MODELS_DIR / f'{model_type}_info.json'
    with open(info_path, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        json_info = {k: v if not isinstance(v, np.ndarray) else v.tolist() 
                    for k, v in info.items() if k != 'history'}
        json.dump(json_info, f, indent=2)
    
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETED")
    logger.info("=" * 60)
    logger.info(f"Model: {model_type}")
    logger.info(f"Test accuracy: {info['test_accuracy']:.4f}")
    logger.info(f"Test F1-score: {info['test_f1']:.4f}")
    logger.info(f"Model saved to: {info['model_path']}")
    
    return model, info


if __name__ == "__main__":
    # Test model building and training
    logging.basicConfig(level=logging.INFO)
    
    # Test build models
    input_shape = (96, 6)
    num_classes = 4
    
    print("\\nTesting LSTM model...")
    model_lstm = build_lstm_model(input_shape, num_classes)
    print(f"Parameters: {model_lstm.count_params():,}")
    
    print("\\nTesting Attention LSTM...")
    model_attn = build_attention_lstm(input_shape, num_classes)
    print(f"Parameters: {model_attn.count_params():,}")
    
    print("\\nTesting CNN-LSTM hybrid...")
    model_cnn = build_cnn_lstm_hybrid(input_shape, num_classes)
    print(f"Parameters: {model_cnn.count_params():,}")
    
    print("\\nAll models built successfully!")
