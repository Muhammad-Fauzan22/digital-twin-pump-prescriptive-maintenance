"""
config.py
=========
Konfigurasi lengkap untuk Digital Twin Prescriptive Maintenance System v2.0
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = OUTPUT_DIR / "models"
LOGS_DIR = OUTPUT_DIR / "logs"

# Create directories
for dir_path in [DATASETS_DIR, OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PUMP CONFIGURATION
# =============================================================================

PUMP_CONFIG = {
    'name': 'CP02-241-P9011B',
    'type': 'Centrifugal Pump - Amine Reflux',
    'location': 'JTB Pertamina',
    'impeller_diameter': 200.0,      # mm
    'impeller_blades': 6,
    'suction_diameter': 80.0,        # mm
    'discharge_diameter': 50.0,      # mm
    'bearing_inner_dia': 40.0,       # mm
    'bearing_outer_dia': 80.0,       # mm
    'bearing_width': 20.0,           # mm
    'shaft_diameter': 40.0,            # mm
    'design_flow': 100.0,              # m³/h
    'design_head': 50.0,               # m
    'design_rpm': 2950.0,              # RPM
    'motor_power': 15.0,               # kW
    'fluid_density': 1000.0,           # kg/m³ (water/amine)
}

# =============================================================================
# SENSOR CONFIGURATION
# =============================================================================

SENSOR_CONFIG = {
    'sampling_rate': 1000.0,           # Hz
    'duration_normal': 3600.0,         # seconds (1 hour per condition)
    'features': [
        'vibration_rms',
        'vibration_kurtosis',
        'tdh_m',
        'efficiency',
        'npsh_margin_m',
        'bearing_temp_c',
    ],
    'target_conditions': [
        'normal',
        'pre_bearing',
        'pre_seal',
        'pre_hydraulic',
    ],
}

# =============================================================================
# LSTM MODEL CONFIGURATION
# =============================================================================

LSTM_CONFIG = {
    'lookback': 96,                    # timestep (24 jam @ 15 menit)
    'lstm_units_1': 64,
    'lstm_units_2': 32,
    'dropout': 0.3,
    'bidirectional': True,
    'dense_units': 16,
    'epochs': 50,
    'batch_size': 32,
    'validation_split': 0.2,
    'early_stopping_patience': 10,
    'learning_rate': 0.001,
    'model_checkpoint': True,
}

# =============================================================================
# PRE-TRAINING CONFIGURATION
# =============================================================================

PRETRAIN_CONFIG = {
    'enabled': True,
    'datasets': [
        'cwru',
        'paderborn',
        'nasa_cmapss',
        'ai4i',
    ],
    'public_data_fraction': 0.7,       # proporsi data publik dalam campuran
    'pretrain_epochs': 50,
    'pretrain_batch_size': 64,
    'pretrain_lr': 0.001,
    'pretrain_validation_split': 0.2,
    'freeze_layers': 2,                # jumlah lapisan awal yang dibekukan
    'fine_tune_lr': 1e-5,              # learning rate lebih kecil untuk fine-tune
    'fine_tune_epochs': 20,
    'fine_tune_batch_size': 16,
    'model_save_path': str(MODELS_DIR / 'pretrained.h5'),
}

# =============================================================================
# DOMAIN ADAPTATION CONFIGURATION
# =============================================================================

DOMAIN_ADAPTATION_CONFIG = {
    'enabled': True,
    'method': 'coral',                 # 'coral', 'mmd', or 'none'
    'lambda_coral': 1.0,               # weight for CORAL loss
    'lambda_mmd': 1.0,                 # weight for MMD loss
}

# =============================================================================
# FEDERATED LEARNING CONFIGURATION (Optional)
# =============================================================================

FEDERATED_CONFIG = {
    'enabled': False,
    'num_clients': 3,
    'rounds': 5,
    'fraction_fit': 1.0,
    'min_fit_clients': 2,
    'min_available_clients': 2,
}

# =============================================================================
# DYNAMIC FMEA CONFIGURATION
# =============================================================================

FMEA_CONFIG = {
    'alpha': 3,                        # bobot probabilitas
    'beta': 2,                         # bobot vibrasi
    'vibration_threshold': 7.1,        # mm/s RMS (ISO 10816)
    'severity_matrix': {
        'normal': 1,
        'pre_bearing': 8,
        'pre_seal': 6,
        'pre_hydraulic': 7,
    },
    'occurrence_base': {
        'normal': 1,
        'pre_bearing': 4,
        'pre_seal': 3,
        'pre_hydraulic': 4,
    },
    'detection': {
        'normal': 1,
        'pre_bearing': 3,
        'pre_seal': 4,
        'pre_hydraulic': 3,
    },
    'risk_thresholds': {
        'low': 100,
        'medium': 200,
        'high': 1000,
    },
}

# =============================================================================
# DATASET URLs AND CONFIGURATIONS
# =============================================================================

DATASET_URLS = {
    'cwru': {
        'base_url': 'https://engineering.case.edu/sites/default/files/',
        'files': [
            '97.mat', '105.mat', '118.mat', '130.mat',  # Normal
            '48.mat', '49.mat', '50.mat',               # 0.007" inner race
            '55.mat', '56.mat', '57.mat',               # 0.007" ball
            '144.mat', '145.mat', '146.mat',            # 0.007" outer race
        ],
        'sampling_rate': 12000,  # Hz (48kHz drive end, 12kHz fan end)
    },
    'paderborn': {
        'base_url': 'https://mb.uni-paderborn.de/fileadmin-mb/kat/Versuchsplan/',
        'files': [
            'K001.mat', 'K002.mat', 'K003.mat',          # Healthy
            'KA01.mat', 'KA02.mat', 'KA03.mat',         # Artificial damage
            'KI01.mat', 'KI02.mat', 'KI03.mat',         # Real damage
        ],
        'sampling_rate': 64000,  # Hz
    },
    'nasa_cmapss': {
        'base_url': 'https://ti.arc.nasa.gov/c/6/',
        'files': [
            'train_FD001.txt',
            'train_FD002.txt',
            'train_FD003.txt',
            'train_FD004.txt',
            'test_FD001.txt',
            'test_FD002.txt',
            'test_FD003.txt',
            'test_FD004.txt',
            'RUL_FD001.txt',
            'RUL_FD002.txt',
            'RUL_FD003.txt',
            'RUL_FD004.txt',
        ],
        'sampling_rate': 1,  # Hz (per cycle)
    },
    'ai4i': {
        'base_url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00601/',
        'files': [
            'ai4i2020.csv',
        ],
        'sampling_rate': 1,  # Not time series
    },
}

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.FileHandler',
            'filename': str(LOGS_DIR / 'digital_twin.log'),
            'mode': 'a',
        },
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'INFO',
            'propagate': True
        }
    }
}

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

VIZ_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 300,
    'color_map': {
        'normal': '#2ecc71',           # Green
        'pre_bearing': '#e74c3c',      # Red
        'pre_seal': '#f39c12',         # Orange
        'pre_hydraulic': '#9b59b6',    # Purple
    },
    '3d_backend': 'pyvista',           # 'pyvista' or 'matplotlib'
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_config(config_name: str):
    """Get configuration by name."""
    configs = {
        'pump': PUMP_CONFIG,
        'sensor': SENSOR_CONFIG,
        'lstm': LSTM_CONFIG,
        'pretrain': PRETRAIN_CONFIG,
        'domain_adaptation': DOMAIN_ADAPTATION_CONFIG,
        'federated': FEDERATED_CONFIG,
        'fmea': FMEA_CONFIG,
        'viz': VIZ_CONFIG,
    }
    return configs.get(config_name, {})

def print_config():
    """Print all configurations."""
    print("=" * 80)
    print("DIGITAL TWIN CONFIGURATION")
    print("=" * 80)
    print(f"\nPump: {PUMP_CONFIG['name']} - {PUMP_CONFIG['type']}")
    print(f"Location: {PUMP_CONFIG['location']}")
    print(f"\nPre-training Enabled: {PRETRAIN_CONFIG['enabled']}")
    print(f"Datasets: {', '.join(PRETRAIN_CONFIG['datasets'])}")
    print(f"Domain Adaptation: {DOMAIN_ADAPTATION_CONFIG['method']}")
    print("=" * 80)

if __name__ == "__main__":
    print_config()
