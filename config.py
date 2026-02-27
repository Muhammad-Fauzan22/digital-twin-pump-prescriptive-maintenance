"""
config.py
=========
Konfigurasi sistem Digital Twin Prescriptive Maintenance.
Semua parameter dapat disesuaikan di sini.
"""

import os
from typing import Dict, List, Tuple


class PumpConfig:
    """Konfigurasi parameter pompa sentrifugal."""
    
    # Identifikasi pompa
    PUMP_TAG = "CP02-241-P9011B"
    PUMP_NAME = "Amine Reflux Centrifugal Pump"
    LOCATION = "JTB Pertamina"
    
    # Parameter geometri (mm)
    IMPELLER_DIAMETER = 200.0
    IMPELLER_BLADES = 6
    IMPELLER_HUB_DIAMETER = 50.0
    SUCTION_DIAMETER = 80.0
    DISCHARGE_DIAMETER = 50.0
    BEARING_INNER_DIA = 40.0
    BEARING_OUTER_DIA = 80.0
    BEARING_WIDTH = 20.0
    SHAFT_DIAMETER = 40.0
    
    # Parameter operasi
    DESIGN_FLOW_RATE = 100.0  # m³/h
    DESIGN_HEAD = 50.0  # m
    DESIGN_RPM = 2950.0
    MOTOR_POWER = 15000.0  # W (15 kW)
    
    # Parameter fluida
    FLUID_DENSITY = 1000.0  # kg/m³ (water)
    FLUID_VISCOSITY = 1e-3  # Pa.s
    VAPOR_PRESSURE = 2338.0  # Pa (water at 20°C)


class CFDConfig:
    """Konfigurasi simulasi CFD."""
    
    # Parameter simulasi
    FLOW_RATE = 100.0  # m³/h
    HEAD = 50.0  # m
    RPM = 2950.0
    
    # Grid parameters
    GRID_SIZE = (50, 50, 30)  # nx, ny, nz
    
    # OpenFOAM settings
    USE_OPENFOAM = False  # Set True jika OpenFOAM terinstal
    OPENFOAM_CASE_DIR = "pump_case"
    MAX_ITERATIONS = 1000


class SensorConfig:
    """Konfigurasi sensor dan data acquisition."""
    
    # Sampling parameters
    SAMPLING_RATE = 1000.0  # Hz
    DURATION_PER_CONDITION = 1800.0  # seconds (30 minutes)
    
    # Sensor channels
    CHANNELS = [
        'vibration_x',
        'vibration_y',
        'vibration_z',
        'suction_pressure',
        'discharge_pressure',
        'flow_rate',
        'bearing_temp_de',
        'bearing_temp_nde',
        'motor_temp',
        'motor_current'
    ]
    
    # Thresholds (ISO 10816)
    VIBRATION_THRESHOLD = 7.1  # mm/s RMS
    TEMPERATURE_THRESHOLD = 80.0  # °C
    CURRENT_THRESHOLD = 25.0  # A


class LSTMConfig:
    """Konfigurasi model LSTM."""
    
    # Model architecture
    LOOKBACK = 96  # 24 hours @ 15-min intervals
    N_FEATURES = 6
    N_CLASSES = 4
    LSTM_UNITS_1 = 64
    LSTM_UNITS_2 = 32
    DROPOUT_RATE = 0.3
    
    # Training parameters
    EPOCHS = 50
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Feature columns (physics-informed)
    FEATURE_COLUMNS = [
        'vibration_rms',
        'vibration_kurtosis',
        'tdh_m',
        'efficiency',
        'npsh_margin_m',
        'bearing_temp_c'
    ]
    
    # Class names
    CLASSES = ['normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic']


class FMEAConfig:
    """Konfigurasi Dynamic FMEA."""
    
    # Weights for dynamic RPN calculation
    ALPHA = 3.0  # Weight for ML probability
    BETA = 2.0   # Weight for vibration ratio
    
    # Vibration threshold (ISO 10816)
    VIBRATION_THRESHOLD = 7.1  # mm/s RMS
    
    # Risk level thresholds
    RPN_LOW = 100
    RPN_MEDIUM = 200
    RPN_HIGH = 300
    
    # FMEA parameters for each failure mode
    FAILURE_MODES = {
        'normal': {
            'severity': 1,
            'occurrence_base': 1,
            'detection': 1,
            'description': 'Normal operation'
        },
        'pre_bearing': {
            'severity': 8,
            'occurrence_base': 3,
            'detection': 4,
            'description': 'Bearing degradation (inner/outer race)'
        },
        'pre_seal': {
            'severity': 6,
            'occurrence_base': 4,
            'detection': 5,
            'description': 'Mechanical seal leakage'
        },
        'pre_hydraulic': {
            'severity': 7,
            'occurrence_base': 3,
            'detection': 6,
            'description': 'Cavitation or hydraulic anomaly'
        }
    }


class VisualizationConfig:
    """Konfigurasi visualisasi 3D."""
    
    # Window settings
    WINDOW_SIZE = (1200, 800)
    BACKGROUND_COLOR = '#1E1E1E'
    SHOW_AXES = True
    
    # Color scheme
    CONDITION_COLORS = {
        'normal': '#00FF00',        # Green
        'pre_bearing': '#FFA500',   # Orange
        'pre_seal': '#FFFF00',      # Yellow
        'pre_hydraulic': '#FF0000', # Red
        'unknown': '#808080'        # Gray
    }
    
    RISK_COLORS = {
        'Low': '#00FF00',
        'Medium': '#FFFF00',
        'High': '#FFA500',
        'Critical': '#FF0000'
    }


class PathConfig:
    """Konfigurasi path file."""
    
    # Directories
    OUTPUT_DIR = "output"
    LOG_DIR = "logs"
    MODEL_DIR = "models"
    
    # Output files
    STEP_FILE = f"{OUTPUT_DIR}/pump_assembly.stp"
    VTK_FILE = f"{OUTPUT_DIR}/pressure.vtk"
    SENSOR_DATA_FILE = f"{OUTPUT_DIR}/sensor_data.csv"
    MODEL_FILE = f"{OUTPUT_DIR}/lstm_model.h5"
    SCALER_FILE = f"{OUTPUT_DIR}/scaler.pkl"
    ENCODER_FILE = f"{OUTPUT_DIR}/label_encoder.pkl"
    SCREENSHOT_FILE = f"{OUTPUT_DIR}/screenshot.png"
    FMEA_REPORT_FILE = f"{OUTPUT_DIR}/fmea_report.json"
    SYSTEM_SUMMARY_FILE = f"{OUTPUT_DIR}/system_summary.json"
    
    @classmethod
    def create_directories(cls):
        """Membuat semua direktori yang diperlukan."""
        for directory in [cls.OUTPUT_DIR, cls.LOG_DIR, cls.MODEL_DIR]:
            os.makedirs(directory, exist_ok=True)


# Global config instance
PUMP = PumpConfig()
CFD = CFDConfig()
SENSOR = SensorConfig()
LSTM = LSTMConfig()
FMEA = FMEAConfig()
VIZ = VisualizationConfig()
PATHS = PathConfig()


def print_config():
    """Print konfigurasi sistem."""
    print("=" * 60)
    print("SYSTEM CONFIGURATION")
    print("=" * 60)
    
    print(f"\\nPump: {PUMP.PUMP_NAME} ({PUMP.PUMP_TAG})")
    print(f"Location: {PUMP.LOCATION}")
    print(f"  - Impeller diameter: {PUMP.IMPELLER_DIAMETER} mm")
    print(f"  - Design flow: {PUMP.DESIGN_FLOW_RATE} m³/h")
    print(f"  - Design head: {PUMP.DESIGN_HEAD} m")
    
    print(f"\\nLSTM Model:")
    print(f"  - Lookback: {LSTM.LOOKBACK} timesteps")
    print(f"  - Features: {LSTM.N_FEATURES}")
    print(f"  - Classes: {LSTM.N_CLASSES}")
    print(f"  - LSTM units: {LSTM.LSTM_UNITS_1} -> {LSTM.LSTM_UNITS_2}")
    
    print(f"\\nFMEA:")
    print(f"  - Alpha (ML weight): {FMEA.ALPHA}")
    print(f"  - Beta (vibration weight): {FMEA.BETA}")
    print(f"  - Vibration threshold: {FMEA.VIBRATION_THRESHOLD} mm/s")
    
    print(f"\\nOutput directory: {PATHS.OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
