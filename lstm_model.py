"""
lstm_model.py
=============
Modul untuk model deep learning LSTM klasifikasi kondisi pompa.
Input: Window time series dengan fitur fisika
Output: Probabilitas 4 kelas (softmax)

Output: Model tersimpan sebagai lstm_model.h5
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from typing import Tuple, Dict, List, Optional


# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class LSTMPredictor:
    """
    Model LSTM untuk prediksi kondisi pompa sentrifugal.
    """
    
    def __init__(self,
                 lookback: int = 96,  # 24 hours @ 15-min intervals
                 n_features: int = 6,
                 n_classes: int = 4,
                 lstm_units_1: int = 64,
                 lstm_units_2: int = 32,
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001):
        """
        Inisialisasi model LSTM.
        
        Parameters:
        -----------
        lookback : int
            Panjang window time series (timesteps)
        n_features : int
            Jumlah fitur input
        n_classes : int
            Jumlah kelas output
        lstm_units_1 : int
            Jumlah unit LSTM layer pertama
        lstm_units_2 : int
            Jumlah unit LSTM layer kedua
        dropout_rate : float
            Rate dropout untuk regularisasi
        learning_rate : float
            Learning rate optimizer
        """
        self.lookback = lookback
        self.n_features = n_features
        self.n_classes = n_classes
        self.lstm_units_1 = lstm_units_1
        self.lstm_units_2 = lstm_units_2
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.history = None
        
        print(f"[LSTM] Initialized model:")
        print(f"  Lookback: {lookback} timesteps")
        print(f"  Features: {n_features}")
        print(f"  Classes: {n_classes}")
        print(f"  LSTM units: {lstm_units_1} -> {lstm_units_2}")
    
    def build_model(self) -> keras.Model:
        """
        Membangun arsitektur model LSTM.
        
        Returns:
        --------
        model : keras.Model
            Model LSTM yang telah dikompilasi
        """
        model = Sequential([
            # First LSTM layer
            LSTM(
                self.lstm_units_1,
                return_sequences=True,
                input_shape=(self.lookback, self.n_features),
                name='lstm_1'
            ),
            BatchNormalization(name='bn_1'),
            Dropout(self.dropout_rate, name='dropout_1'),
            
            # Second LSTM layer
            LSTM(
                self.lstm_units_2,
                return_sequences=False,
                name='lstm_2'
            ),
            BatchNormalization(name='bn_2'),
            Dropout(self.dropout_rate, name='dropout_2'),
            
            # Dense layers
            Dense(32, activation='relu', name='dense_1'),
            Dropout(self.dropout_rate / 2, name='dropout_3'),
            
            # Output layer
            Dense(self.n_classes, activation='softmax', name='output')
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall'),
                    tf.keras.metrics.F1Score(name='f1_score')]
        )
        
        self.model = model
        
        print(f"[LSTM] Model built successfully")
        model.summary()
        
        return model
    
    def prepare_data(self, 
                     df: pd.DataFrame,
                     feature_columns: List[str] = None,
                     target_column: str = 'condition') -> Tuple[np.ndarray, ...]:
        """
        Mempersiapkan data untuk training LSTM.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame dengan data sensor
        feature_columns : list
            List nama kolom fitur
        target_column : str
            Nama kolom target
            
        Returns:
        --------
        X_train, X_val, X_test, y_train, y_val, y_test : np.ndarray
            Data yang telah diproses dan dibagi
        """
        print(f"[LSTM] Preparing data...")
        
        # Default feature columns (physics-informed features)
        if feature_columns is None:
            feature_columns = [
                'vibration_rms',
                'vibration_kurtosis',
                'tdh_m',
                'efficiency',
                'npsh_margin_m',
                'bearing_temp_c'
            ]
        
        self.feature_columns = feature_columns
        
        # Extract features and target
        X = df[feature_columns].values
        y = df[target_column].values
        
        print(f"[LSTM] Feature columns: {feature_columns}")
        print(f"[LSTM] Data shape: {X.shape}")
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded, num_classes=self.n_classes)
        
        print(f"[LSTM] Classes: {self.label_encoder.classes_}")
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_categorical)
        
        print(f"[LSTM] Sequence shape: {X_seq.shape}")
        print(f"[LSTM] Target shape: {y_seq.shape}")
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_seq, y_seq, test_size=0.15, random_state=42, stratify=np.argmax(y_seq, axis=1)
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42, stratify=np.argmax(y_temp, axis=1)
        )
        
        print(f"[LSTM] Train: {X_train.shape[0]} samples")
        print(f"[LSTM] Validation: {X_val.shape[0]} samples")
        print(f"[LSTM] Test: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def _create_sequences(self, 
                         X: np.ndarray, 
                         y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Membuat sequences dari data time series.
        
        Parameters:
        -----------
        X : np.ndarray
            Data fitur (n_samples, n_features)
        y : np.ndarray
            Data target (n_samples, n_classes)
            
        Returns:
        --------
        X_seq : np.ndarray
            Sequences (n_sequences, lookback, n_features)
        y_seq : np.ndarray
            Target untuk setiap sequence
        """
        X_seq = []
        y_seq = []
        
        for i in range(len(X) - self.lookback):
            X_seq.append(X[i:(i + self.lookback)])
            # Use the label at the end of the sequence
            y_seq.append(y[i + self.lookback - 1])
        
        return np.array(X_seq), np.array(y_seq)
    
    def calculate_class_weights(self, y: np.ndarray) -> Dict[int, float]:
        """
        Menghitung class weights untuk imbalanced dataset.
        
        Parameters:
        -----------
        y : np.ndarray
            Data target
            
        Returns:
        --------
        class_weights : dict
            Dictionary class weights
        """
        # Get class counts
        y_classes = np.argmax(y, axis=1)
        unique, counts = np.unique(y_classes, return_counts=True)
        
        # Calculate weights (inverse frequency)
        total = len(y_classes)
        weights = {i: total / (len(unique) * count) for i, count in zip(unique, counts)}
        
        print(f"[LSTM] Class weights:")
        for cls, weight in weights.items():
            class_name = self.label_encoder.inverse_transform([cls])[0]
            print(f"  {class_name}: {weight:.3f}")
        
        return weights
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray,
              y_val: np.ndarray,
              epochs: int = 50,
              batch_size: int = 32,
              use_class_weights: bool = True) -> keras.callbacks.History:
        """
        Melatih model LSTM.
        
        Parameters:
        -----------
        X_train, y_train : np.ndarray
            Data training
        X_val, y_val : np.ndarray
            Data validasi
        epochs : int
            Jumlah epoch training
        batch_size : int
            Ukuran batch
        use_class_weights : bool
            Gunakan class weights untuk imbalanced data
            
        Returns:
        --------
        history : keras.callbacks.History
            History training
        """
        print(f"[LSTM] Training model...")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        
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
                min_lr=1e-6,
                verbose=1
            ),
            ModelCheckpoint(
                'output/lstm_model_best.h5',
                monitor='val_f1_score',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]
        
        # Class weights
        class_weights = None
        if use_class_weights:
            class_weights = self.calculate_class_weights(y_train)
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"[LSTM] Training completed")
        print(f"  Best val accuracy: {max(self.history.history['val_accuracy']):.4f}")
        print(f"  Best val F1: {max(self.history.history['val_f1_score']):.4f}")
        
        return self.history
    
    def evaluate(self, 
                 X_test: np.ndarray, 
                 y_test: np.ndarray,
                 save_plots: bool = True) -> Dict[str, float]:
        """
        Mengevaluasi model pada data test.
        
        Parameters:
        -----------
        X_test, y_test : np.ndarray
            Data test
        save_plots : bool
            Simpan plot evaluasi
            
        Returns:
        --------
        metrics : dict
            Dictionary metrik evaluasi
        """
        print(f"[LSTM] Evaluating model...")
        
        # Predictions
        y_pred_prob = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Metrics
        test_loss, test_acc, test_precision, test_recall, test_f1 = self.model.evaluate(
            X_test, y_test, verbose=0
        )
        
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        
        metrics = {
            'test_loss': test_loss,
            'test_accuracy': test_acc,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }
        
        print(f"[LSTM] Test metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Classification report
        print(f"\n[LSTM] Classification Report:")
        target_names = self.label_encoder.classes_
        print(classification_report(y_true, y_pred, target_names=target_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print(f"\n[LSTM] Confusion Matrix:")
        print(cm)
        
        # Save plots
        if save_plots:
            self._plot_confusion_matrix(cm, target_names)
            self._plot_training_history()
            self._plot_predictions(y_true, y_pred, y_pred_prob)
        
        return metrics
    
    def _plot_confusion_matrix(self, 
                                cm: np.ndarray, 
                                target_names: List[str]):
        """
        Plot confusion matrix.
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names,
                   yticklabels=target_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('output/confusion_matrix.png', dpi=150)
        plt.close()
        print(f"[LSTM] Confusion matrix saved to: output/confusion_matrix.png")
    
    def _plot_training_history(self):
        """
        Plot training history.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Train')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        
        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Train')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Val')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        
        # F1 Score
        axes[1, 0].plot(self.history.history['f1_score'], label='Train')
        axes[1, 0].plot(self.history.history['val_f1_score'], label='Val')
        axes[1, 0].set_title('F1 Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        
        # Learning rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
        
        plt.tight_layout()
        plt.savefig('output/training_history.png', dpi=150)
        plt.close()
        print(f"[LSTM] Training history saved to: output/training_history.png")
    
    def _plot_predictions(self,
                          y_true: np.ndarray,
                          y_pred: np.ndarray,
                          y_pred_prob: np.ndarray):
        """
        Plot prediction probabilities.
        """
        plt.figure(figsize=(12, 6))
        
        # Plot probability distribution for each class
        for i, class_name in enumerate(self.label_encoder.classes_):
            plt.subplot(2, 2, i+1)
            prob_class = y_pred_prob[y_true == i, i]
            plt.hist(prob_class, bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'{class_name} - Prediction Confidence')
            plt.xlabel('Probability')
            plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('output/prediction_probabilities.png', dpi=150)
        plt.close()
        print(f"[LSTM] Prediction probabilities saved to: output/prediction_probabilities.png")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Melakukan prediksi dengan model.
        
        Parameters:
        -----------
        X : np.ndarray
            Data input (n_samples, lookback, n_features)
            
        Returns:
        --------
        probabilities : np.ndarray
            Probabilitas untuk setiap kelas
        predictions : np.ndarray
            Kelas prediksi
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        probabilities = self.model.predict(X, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        
        return probabilities, predictions
    
    def predict_single_window(self, 
                               window_data: pd.DataFrame) -> Dict[str, any]:
        """
        Prediksi untuk single window data.
        
        Parameters:
        -----------
        window_data : pd.DataFrame
            DataFrame dengan window data
            
        Returns:
        --------
        result : dict
            Dictionary dengan hasil prediksi
        """
        # Extract and scale features
        X = window_data[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        # Reshape for LSTM (1, lookback, n_features)
        X_seq = X_scaled.reshape(1, self.lookback, self.n_features)
        
        # Predict
        prob, pred = self.predict(X_seq)
        
        # Format results
        class_names = self.label_encoder.classes_
        prob_dict = {name: float(p) for name, p in zip(class_names, prob[0])}
        
        result = {
            'predicted_class': class_names[pred[0]],
            'probabilities': prob_dict,
            'confidence': float(prob[0][pred[0]]),
            'all_probabilities': prob[0].tolist()
        }
        
        return result
    
    def save_model(self, 
                   model_path: str = "output/lstm_model.h5",
                   scaler_path: str = "output/scaler.pkl",
                   encoder_path: str = "output/label_encoder.pkl"):
        """
        Menyimpan model dan preprocessor.
        """
        # Save Keras model
        self.model.save(model_path)
        print(f"[LSTM] Model saved to: {model_path}")
        
        # Save scaler
        joblib.dump(self.scaler, scaler_path)
        print(f"[LSTM] Scaler saved to: {scaler_path}")
        
        # Save label encoder
        joblib.dump(self.label_encoder, encoder_path)
        print(f"[LSTM] Label encoder saved to: {encoder_path}")
        
        # Save config
        config = {
            'lookback': self.lookback,
            'n_features': self.n_features,
            'n_classes': self.n_classes,
            'lstm_units_1': self.lstm_units_1,
            'lstm_units_2': self.lstm_units_2,
            'dropout_rate': self.dropout_rate,
            'feature_columns': self.feature_columns
        }
        
        with open('output/model_config.json', 'w') as f:
            json.dump(config, f, indent=2)
        print(f"[LSTM] Config saved to: output/model_config.json")
    
    def load_model(self,
                   model_path: str = "output/lstm_model.h5",
                   scaler_path: str = "output/scaler.pkl",
                   encoder_path: str = "output/label_encoder.pkl"):
        """
        Memuat model dan preprocessor.
        """
        # Load Keras model
        self.model = load_model(model_path)
        print(f"[LSTM] Model loaded from: {model_path}")
        
        # Load scaler
        self.scaler = joblib.load(scaler_path)
        print(f"[LSTM] Scaler loaded from: {scaler_path}")
        
        # Load label encoder
        self.label_encoder = joblib.load(encoder_path)
        print(f"[LSTM] Label encoder loaded from: {encoder_path}")
        
        # Load config
        with open('output/model_config.json', 'r') as f:
            config = json.load(f)
        self.lookback = config['lookback']
        self.n_features = config['n_features']
        self.feature_columns = config['feature_columns']
        
        print(f"[LSTM] Model ready for inference")


def train_lstm_model(data_path: str = "output/sensor_data.csv",
                     model_path: str = "output/lstm_model.h5",
                     epochs: int = 50,
                     batch_size: int = 32) -> LSTMPredictor:
    """
    Fungsi utama untuk training model LSTM.
    
    Parameters:
    -----------
    data_path : str
        Path ke file CSV data sensor
    model_path : str
        Path untuk menyimpan model
    epochs : int
        Jumlah epoch training
    batch_size : int
        Ukuran batch
        
    Returns:
    --------
    predictor : LSTMPredictor
        Model yang telah dilatih
    """
    print("=" * 60)
    print("LSTM MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    print(f"[LSTM] Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"[LSTM] Loaded {len(df)} samples")
    
    # Initialize model
    predictor = LSTMPredictor(
        lookback=96,  # 24 hours @ 15-min intervals
        n_features=6,
        n_classes=4,
        lstm_units_1=64,
        lstm_units_2=32,
        dropout_rate=0.3
    )
    
    # Build model
    predictor.build_model()
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = predictor.prepare_data(df)
    
    # Train model
    predictor.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    metrics = predictor.evaluate(X_test, y_test)
    
    # Save model
    predictor.save_model(model_path)
    
    print("=" * 60)
    
    return predictor


def main_training():
    """
    Entry point untuk training.
    """
    predictor = train_lstm_model()
    print("\nTraining completed successfully!")
    return predictor


if __name__ == "__main__":
    # Test training
    main_training()
