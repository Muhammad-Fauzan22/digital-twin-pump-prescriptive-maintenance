"""
Digital Twin Prescriptive Maintenance System v3.0 (Industry 5.0)
================================================================
Version: 3.0
Author: AI Assistant
Description: Comprehensive Digital Twin system with pre-training on public datasets,
             transfer learning, PINNs, XAI, RL-based maintenance optimization,
             real-time IoT streaming, and industrial interoperability (AAS/OPC UA).
"""

__version__ = "3.0.0"
__author__ = "Digital Twin Team"

# Core modules (always available)
from . import config
from . import utils
from . import data_generator
from . import lstm_model
from . import dynamic_fmea

# Advanced training modules (optional - some may require additional dependencies)
try:
    from . import pretrain
except Exception:
    pass

try:
    from . import transfer_learning
except Exception:
    pass

try:
    from . import domain_adaptation
except Exception:
    pass

try:
    from . import federated
except Exception:
    pass

try:
    from . import dataset_loader
except Exception:
    pass

# Industry 5.0 modules (optional)
try:
    from . import physics_pinn
except Exception:
    pass

try:
    from . import iot_simulator
except Exception:
    pass

try:
    from . import rul_predictor
except Exception:
    pass

try:
    from . import explain
except Exception:
    pass

try:
    from . import rl_maintenance
except Exception:
    pass

try:
    from . import cost_analysis
except Exception:
    pass

try:
    from . import web_dashboard
except Exception:
    pass

try:
    from . import extended_data_generator
except Exception:
    pass

try:
    from . import aas_server
except Exception:
    pass

__all__ = [
    # Core
    'config',
    'utils',
    'data_generator',
    'lstm_model',
    'dynamic_fmea',
    # Advanced Training
    'pretrain',
    'transfer_learning',
    'domain_adaptation',
    'federated',
    'dataset_loader',
    # Industry 5.0
    'physics_pinn',
    'iot_simulator',
    'rul_predictor',
    'explain',
    'rl_maintenance',
    'cost_analysis',
    'web_dashboard',
    'extended_data_generator',
    'aas_server',
]
