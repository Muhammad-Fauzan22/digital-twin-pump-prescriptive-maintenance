"""
demo_no_viz.py
==============
Versi demo tanpa visualisasi 3D (tanpa PyVista).
Menjalankan semua komponen kecuali visualisasi interaktif.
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

# Import modules
from pump_geometry_simple import build_pump_assembly_simple
from cfd_simulation import run_cfd_simulation
from data_generator import generate_all_sensor_data
from lstm_model import train_lstm_model, LSTMPredictor
from dynamic_fmea import DynamicFMEA


def create_output_directory():
    """Membuat direktori output."""
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir


def run_demo():
    """
    Menjalankan demo lengkap tanpa visualisasi 3D.
    """
    print("=" * 80)
    print("DIGITAL TWIN PRESCRIPTIVE MAINTENANCE SYSTEM")
    print("Pompa Sentrifugal Amine Reflux (CP02-241-P9011B)")
    print("JTB Pertamina")
    print("=" * 80)
    print("\nMode: Demo tanpa visualisasi 3D (PyVista tidak diperlukan)")
    
    start_time = time.time()
    create_output_directory()
    
    # Step 1: Geometry
    print("\n" + "=" * 60)
    print("STEP 1: GEOMETRY GENERATION")
    print("=" * 60)
    try:
        mesh = build_pump_assembly_simple("output/pump_assembly.stp")
        print("✓ Geometry created successfully")
    except Exception as e:
        print(f"✗ Error: {e}")
        return
    
    # Step 2: CFD
    print("\n" + "=" * 60)
    print("STEP 2: CFD SIMULATION")
    print("=" * 60)
    try:
        success, pressure = run_cfd_simulation(
            "output/pump_assembly.stp",
            "output/pressure.vtk",
            use_openfoam=False
        )
        if success:
            print("✓ CFD simulation completed")
        else:
            print("⚠ Using synthetic pressure data")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Step 3: Data Generation
    print("\n" + "=" * 60)
    print("STEP 3: SYNTHETIC SENSOR DATA")
    print("=" * 60)
    try:
        df = generate_all_sensor_data(
            output_file="output/sensor_data.csv",
            duration_per_condition=300  # 5 minutes per condition
        )
        print(f"✓ Generated {len(df)} samples")
        print("\nClass distribution:")
        print(df['condition'].value_counts())
    except Exception as e:
        print(f"✗ Error: {e}")
        return
    
    # Step 4: LSTM Training
    print("\n" + "=" * 60)
    print("STEP 4: LSTM MODEL TRAINING")
    print("=" * 60)
    try:
        predictor = train_lstm_model(
            data_path="output/sensor_data.csv",
            model_path="output/lstm_model.h5",
            epochs=5,  # Reduced for demo
            batch_size=32
        )
        print("✓ Model training completed")
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 5: Real-time Simulation
    print("\n" + "=" * 60)
    print("STEP 5: REAL-TIME SIMULATION")
    print("=" * 60)
    try:
        fmea = DynamicFMEA()
        
        # Get latest data
        lookback = predictor.lookback
        latest_data = df.iloc[-lookback:].copy()
        
        # Predict
        prediction = predictor.predict_single_window(latest_data)
        
        print("\nPREDICTION RESULTS:")
        print(f"  Predicted condition: {prediction['predicted_class']}")
        print(f"  Confidence: {prediction['confidence']:.3f}")
        print("  Probabilities:")
        for cond, prob in prediction['probabilities'].items():
            print(f"    {cond}: {prob:.3f}")
        
        # FMEA
        vibration_rms = latest_data['vibration_rms'].iloc[-1]
        fmea_result = fmea.compute_dynamic_rpn(
            prediction['predicted_class'],
            prediction['confidence'],
            vibration_rms
        )
        
        print("\nFMEA RESULTS:")
        print(f"  Failure mode: {fmea_result['failure_mode']}")
        print(f"  RPN: {fmea_result['rpn']}")
        print(f"  Risk level: {fmea_result['risk_level']}")
        print(f"  Recommendation: {fmea_result['recommendation']}")
        
        # Save FMEA report
        fmea.generate_fmea_report(
            prediction['probabilities'],
            vibration_rms,
            "output/fmea_report.json"
        )
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 6: Create static plots
    print("\n" + "=" * 60)
    print("STEP 6: GENERATING PLOTS")
    print("=" * 60)
    try:
        # Plot 1: Sensor data overview
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        
        # Vibration RMS
        axes[0, 0].plot(df['time'], df['vibration_rms'])
        axes[0, 0].set_title('Vibration RMS')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('mm/s')
        axes[0, 0].axhline(y=7.1, color='r', linestyle='--', label='ISO 10816 Threshold')
        axes[0, 0].legend()
        
        # TDH
        axes[0, 1].plot(df['time'], df['tdh_m'])
        axes[0, 1].set_title('Total Dynamic Head')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('m')
        
        # Efficiency
        axes[1, 0].plot(df['time'], df['efficiency'] * 100)
        axes[1, 0].set_title('Pump Efficiency')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('%')
        
        # NPSH Margin
        axes[1, 1].plot(df['time'], df['npsh_margin_m'])
        axes[1, 1].set_title('NPSH Margin')
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('m')
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        
        # Bearing Temperature
        axes[2, 0].plot(df['time'], df['bearing_temp_c'])
        axes[2, 0].set_title('Bearing Temperature')
        axes[2, 0].set_xlabel('Time (s)')
        axes[2, 0].set_ylabel('°C')
        
        # Condition distribution
        condition_counts = df['condition'].value_counts()
        axes[2, 1].bar(condition_counts.index, condition_counts.values)
        axes[2, 1].set_title('Condition Distribution')
        axes[2, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('output/sensor_data_overview.png', dpi=150)
        print("✓ Saved: output/sensor_data_overview.png")
        plt.close()
        
        # Plot 2: Prediction probabilities
        fig, ax = plt.subplots(figsize=(8, 6))
        conditions = list(prediction['probabilities'].keys())
        probs = list(prediction['probabilities'].values())
        colors = ['green', 'orange', 'yellow', 'red']
        
        bars = ax.bar(conditions, probs, color=colors, edgecolor='black')
        ax.set_ylim(0, 1)
        ax.set_ylabel('Probability')
        ax.set_title('LSTM Prediction Probabilities')
        
        # Add value labels on bars
        for bar, prob in zip(bars, probs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{prob:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('output/prediction_probabilities.png', dpi=150)
        print("✓ Saved: output/prediction_probabilities.png")
        plt.close()
        
    except Exception as e:
        print(f"✗ Error creating plots: {e}")
    
    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Execution time: {elapsed:.1f} seconds")
    print("\nOutput files:")
    print("  • output/pump_assembly.stl - 3D pump geometry")
    print("  • output/pressure.vtk - CFD pressure field")
    print("  • output/sensor_data.csv - Synthetic sensor data")
    print("  • output/lstm_model.h5 - Trained LSTM model")
    print("  • output/fmea_report.json - FMEA analysis")
    print("  • output/sensor_data_overview.png - Sensor data plots")
    print("  • output/prediction_probabilities.png - Prediction results")
    print("\nFinal Assessment:")
    print(f"  Condition: {prediction['predicted_class'].upper()}")
    print(f"  Confidence: {prediction['confidence']*100:.1f}%")
    print(f"  Risk Level: {fmea_result['risk_level']} (RPN: {fmea_result['rpn']})")
    print(f"  Action: {fmea_result['recommendation']}")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
