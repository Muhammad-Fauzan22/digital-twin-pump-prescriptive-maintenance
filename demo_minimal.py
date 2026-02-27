"""
demo_minimal.py
===============
Versi minimal tanpa PyVista - hanya data dan model.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def generate_synthetic_data(output_file="output/sensor_data.csv"):
    """
    Generate synthetic sensor data for 4 conditions.
    """
    print("=" * 60)
    print("GENERATING SYNTHETIC SENSOR DATA")
    print("=" * 60)
    
    conditions = ['normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic']
    all_data = []
    
    for condition in conditions:
        print(f"\nGenerating {condition} data...")
        
        # Generate 1000 samples per condition
        n_samples = 1000
        
        # Time
        time_arr = np.arange(n_samples) * 0.1  # 10 Hz
        
        # Base vibration characteristics
        if condition == 'normal':
            vibration_rms = np.random.normal(2.0, 0.3, n_samples)
            vibration_kurtosis = np.random.normal(3.0, 0.5, n_samples)
            tdh = np.random.normal(50, 1, n_samples)
            efficiency = np.random.normal(0.82, 0.02, n_samples)
            npsh_margin = np.random.normal(5.0, 0.5, n_samples)
            bearing_temp = np.random.normal(45, 2, n_samples)
            
        elif condition == 'pre_bearing':
            # Increasing vibration over time
            trend = np.linspace(2.0, 5.0, n_samples)
            vibration_rms = trend + np.random.normal(0, 0.5, n_samples)
            vibration_kurtosis = np.random.normal(4.5, 1.0, n_samples)
            tdh = np.random.normal(49, 1.5, n_samples)
            efficiency = np.random.normal(0.80, 0.03, n_samples)
            npsh_margin = np.random.normal(4.8, 0.6, n_samples)
            bearing_temp = 45 + np.linspace(0, 15, n_samples) + np.random.normal(0, 2, n_samples)
            
        elif condition == 'pre_seal':
            vibration_rms = np.random.normal(3.0, 0.4, n_samples)
            vibration_kurtosis = np.random.normal(3.5, 0.8, n_samples)
            # Decreasing head due to leakage
            tdh = np.linspace(50, 47, n_samples) + np.random.normal(0, 1, n_samples)
            efficiency = np.linspace(0.82, 0.75, n_samples) + np.random.normal(0, 0.02, n_samples)
            npsh_margin = np.random.normal(4.5, 0.7, n_samples)
            bearing_temp = np.random.normal(48, 3, n_samples)
            
        else:  # pre_hydraulic (cavitation)
            vibration_rms = np.random.normal(4.5, 0.6, n_samples)
            vibration_kurtosis = np.random.normal(5.0, 1.2, n_samples)
            tdh = np.linspace(50, 45, n_samples) + np.random.normal(0, 2, n_samples)
            efficiency = np.linspace(0.82, 0.70, n_samples) + np.random.normal(0, 0.03, n_samples)
            # Decreasing NPSH margin
            npsh_margin = np.linspace(5.0, 2.0, n_samples) + np.random.normal(0, 0.5, n_samples)
            bearing_temp = np.random.normal(50, 4, n_samples)
        
        # Create DataFrame for this condition
        df_condition = pd.DataFrame({
            'time': time_arr,
            'vibration_rms': vibration_rms,
            'vibration_kurtosis': vibration_kurtosis,
            'tdh_m': tdh,
            'efficiency': efficiency,
            'npsh_margin_m': npsh_margin,
            'bearing_temp_c': bearing_temp,
            'condition': condition
        })
        
        all_data.append(df_condition)
        print(f"  Generated {n_samples} samples")
    
    # Combine all conditions
    df = pd.concat(all_data, ignore_index=True)
    
    # Shuffle data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Total samples: {len(df)}")
    print(f"✓ Saved to: {output_file}")
    print("\nClass distribution:")
    print(df['condition'].value_counts())
    
    return df


def prepare_sequences(data, lookback=96):
    """
    Prepare sequences for LSTM training.
    """
    print(f"\nPreparing sequences with lookback={lookback}...")
    
    # Select features
    feature_cols = ['vibration_rms', 'vibration_kurtosis', 'tdh_m', 
                   'efficiency', 'npsh_margin_m', 'bearing_temp_c']
    
    # Encode labels
    le = LabelEncoder()
    data['label'] = le.fit_transform(data['condition'])
    
    X, y = [], []
    
    # Group by condition to ensure we don't mix conditions in sequences
    for condition in data['condition'].unique():
        condition_data = data[data['condition'] == condition].copy()
        condition_data = condition_data.sort_values('time').reset_index(drop=True)
        
        features = condition_data[feature_cols].values
        labels = condition_data['label'].values
        
        # Create sequences
        for i in range(len(features) - lookback):
            X.append(features[i:i+lookback])
            y.append(labels[i+lookback])
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"  Created {len(X)} sequences")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    
    return X, y, le


def build_lstm_model(input_shape, num_classes):
    """
    Build LSTM model for classification.
    """
    print("\nBuilding LSTM model...")
    
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dropout(0.3),
        Dense(16, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"  Input shape: {input_shape}")
    print(f"  Number of classes: {num_classes}")
    print("  Model architecture:")
    model.summary()
    
    return model


def train_model(X, y, model_path="output/lstm_model.h5"):
    """
    Train LSTM model.
    """
    print("\n" + "=" * 60)
    print("TRAINING LSTM MODEL")
    print("=" * 60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Normalize features
    scaler = StandardScaler()
    
    # Reshape for scaling
    X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
    X_val_reshaped = X_val.reshape(-1, X_val.shape[-1])
    X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
    
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_val_scaled = scaler.transform(X_val_reshaped)
    X_test_scaled = scaler.transform(X_test_reshaped)
    
    # Reshape back
    X_train = X_train_scaled.reshape(X_train.shape)
    X_val = X_val_scaled.reshape(X_val.shape)
    X_test = X_test_scaled.reshape(X_test.shape)
    
    # Build model
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]), len(np.unique(y)))
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True)
    ]
    
    # Train
    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test accuracy: {test_acc:.4f}")
    
    # Predictions
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes))
    
    # Save scaler
    import joblib
    joblib.dump(scaler, "output/scaler.pkl")
    
    print(f"\n✓ Model saved to: {model_path}")
    print(f"✓ Scaler saved to: output/scaler.pkl")
    
    return model, scaler, history


def compute_fmea(probabilities, vibration_rms, condition):
    """
    Compute Dynamic FMEA.
    """
    print("\n" + "=" * 60)
    print("DYNAMIC FMEA ANALYSIS")
    print("=" * 60)
    
    # FMEA parameters for each condition
    fmea_params = {
        'normal': {'S': 5, 'O_base': 2, 'D': 2, 'mode': 'Normal Operation'},
        'pre_bearing': {'S': 8, 'O_base': 4, 'D': 3, 'mode': 'Bearing Degradation'},
        'pre_seal': {'S': 6, 'O_base': 3, 'D': 4, 'mode': 'Seal Leakage'},
        'pre_hydraulic': {'S': 7, 'O_base': 4, 'D': 3, 'mode': 'Cavitation'}
    }
    
    params = fmea_params.get(condition, fmea_params['normal'])
    
    # Dynamic occurrence calculation
    alpha = 3
    beta = 2
    vibration_threshold = 7.1  # ISO 10816
    
    prob_fail = max(probabilities.values())
    
    O_dyn = min(10, params['O_base'] + alpha * prob_fail + 
                beta * (vibration_rms / vibration_threshold))
    
    # RPN calculation
    RPN = params['S'] * O_dyn * params['D']
    
    # Risk level
    if RPN < 100:
        risk_level = "LOW"
        recommendation = "Continue normal monitoring"
    elif RPN < 200:
        risk_level = "MEDIUM"
        recommendation = "Schedule maintenance within 30 days"
    else:
        risk_level = "HIGH"
        recommendation = "Immediate inspection required"
    
    result = {
        'failure_mode': params['mode'],
        'severity': params['S'],
        'occurrence_dynamic': round(O_dyn, 2),
        'detection': params['D'],
        'rpn': round(RPN, 1),
        'risk_level': risk_level,
        'recommendation': recommendation
    }
    
    print(f"\nFailure Mode: {result['failure_mode']}")
    print(f"Severity (S): {result['severity']}")
    print(f"Dynamic Occurrence (O): {result['occurrence_dynamic']}")
    print(f"Detection (D): {result['detection']}")
    print(f"RPN: {result['rpn']}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Recommendation: {result['recommendation']}")
    
    return result


def plot_results(history, df, output_dir="output"):
    """
    Create plots.
    """
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    
    # Plot 1: Training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['loss'], label='Train')
    axes[0].plot(history.history['val_loss'], label='Validation')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    axes[1].plot(history.history['accuracy'], label='Train')
    axes[1].plot(history.history['val_accuracy'], label='Validation')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=150)
    print("✓ Saved: training_history.png")
    plt.close()
    
    # Plot 2: Sensor data overview
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    axes[0, 0].plot(df['time'], df['vibration_rms'])
    axes[0, 0].set_title('Vibration RMS')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('mm/s')
    axes[0, 0].axhline(y=7.1, color='r', linestyle='--', label='Threshold')
    axes[0, 0].legend()
    
    axes[0, 1].plot(df['time'], df['tdh_m'])
    axes[0, 1].set_title('Total Dynamic Head')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('m')
    
    axes[1, 0].plot(df['time'], df['efficiency'] * 100)
    axes[1, 0].set_title('Pump Efficiency')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('%')
    
    axes[1, 1].plot(df['time'], df['npsh_margin_m'])
    axes[1, 1].set_title('NPSH Margin')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('m')
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    
    axes[2, 0].plot(df['time'], df['bearing_temp_c'])
    axes[2, 0].set_title('Bearing Temperature')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].set_ylabel('°C')
    
    condition_counts = df['condition'].value_counts()
    axes[2, 1].bar(condition_counts.index, condition_counts.values)
    axes[2, 1].set_title('Condition Distribution')
    axes[2, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/sensor_data_overview.png', dpi=150)
    print("✓ Saved: sensor_data_overview.png")
    plt.close()


def main():
    """
    Main function.
    """
    print("=" * 80)
    print("DIGITAL TWIN PRESCRIPTIVE MAINTENANCE SYSTEM")
    print("Minimal Demo Version (No PyVista)")
    print("=" * 80)
    
    start_time = time.time()
    
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    # Step 1: Generate data
    df = generate_synthetic_data()
    
    # Step 2: Prepare sequences
    X, y, label_encoder = prepare_sequences(df, lookback=96)
    
    # Step 3: Train model
    model, scaler, history = train_model(X, y)
    
    # Step 4: Make prediction on latest data
    print("\n" + "=" * 60)
    print("REAL-TIME PREDICTION")
    print("=" * 60)
    
    # Get latest window
    latest_window = X[-1:]
    prediction = model.predict(latest_window, verbose=0)[0]
    
    # Get condition with highest probability
    predicted_class = np.argmax(prediction)
    predicted_condition = label_encoder.inverse_transform([predicted_class])[0]
    confidence = prediction[predicted_class]
    
    print(f"\nPredicted Condition: {predicted_condition}")
    print(f"Confidence: {confidence:.3f}")
    print("\nAll Probabilities:")
    probabilities = {}
    for i, prob in enumerate(prediction):
        condition = label_encoder.inverse_transform([i])[0]
        probabilities[condition] = prob
        print(f"  {condition}: {prob:.3f}")
    
    # Get vibration from latest data
    vibration_rms = df['vibration_rms'].iloc[-1]
    
    # Step 5: FMEA
    fmea_result = compute_fmea(probabilities, vibration_rms, predicted_condition)
    
    # Step 6: Generate plots
    plot_results(history, df)
    
    # Save summary
    summary = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'predicted_condition': predicted_condition,
        'confidence': float(confidence),
        'probabilities': {k: float(v) for k, v in probabilities.items()},
        'fmea': fmea_result,
        'vibration_rms': float(vibration_rms)
    }
    
    with open('output/system_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Summary saved to: output/system_summary.json")
    
    # Final report
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Execution time: {elapsed:.1f} seconds")
    print("\nOutput files:")
    print("  • output/sensor_data.csv - Synthetic sensor data")
    print("  • output/lstm_model.h5 - Trained LSTM model")
    print("  • output/scaler.pkl - Feature scaler")
    print("  • output/training_history.png - Training curves")
    print("  • output/sensor_data_overview.png - Sensor data plots")
    print("  • output/system_summary.json - Complete summary")
    print(f"\nFinal Assessment:")
    print(f"  Condition: {predicted_condition.upper()}")
    print(f"  Confidence: {confidence*100:.1f}%")
    print(f"  Risk Level: {fmea_result['risk_level']} (RPN: {fmea_result['rpn']})")
    print(f"  Action: {fmea_result['recommendation']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
