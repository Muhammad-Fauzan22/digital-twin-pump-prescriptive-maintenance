# Digital Twin Prescriptive Maintenance System - Project Summary

## Overview
Sistem Digital Twin Production-Grade untuk pompa sentrifugal Amine Reflux (CP02-241-P9011B) dengan fitur pre-training, transfer learning, dan federated learning.

## File Structure

### 📁 src/ - Source Code v2.0 (Production-Grade)

| File | Purpose | Key Features |
|------|---------|--------------|
| `__init__.py` | Package initialization | Version info, module exports |
| `config.py` | Centralized configuration | PUMP_CONFIG, LSTM_CONFIG, PRETRAIN_CONFIG, FMEA_CONFIG |
| `main.py` | Main orchestrator | CLI interface, pipeline execution, all modes |
| `dataset_loader.py` | Public dataset loader | CWRU, Paderborn, NASA C-MAPSS, AI4I download/load |
| `data_generator.py` | Synthetic data generator | 4 conditions, physics-based features, HybridDataGenerator |
| `pretrain.py` | Pre-training module | Build base LSTM, train on public data, freeze layers |
| `transfer_learning.py` | Transfer learning | Fine-tuning, progressive unfreezing, adaptation |
| `domain_adaptation.py` | Domain adaptation | CORAL loss, MMD loss, DANN, distribution alignment |
| `federated.py` | Federated learning | Flower client/server, DP-SGD, simulation |
| `lstm_model.py` | LSTM architectures | Standard LSTM, Attention LSTM, CNN-LSTM hybrid |
| `dynamic_fmea.py` | Dynamic FMEA | RPN calculation, risk assessment, recommendations |
| `pump_geometry.py` | 3D modeling | pythonOCC, STEP export, parametric design |
| `cfd_simulation.py` | CFD simulation | OpenFOAM integration, synthetic pressure field |
| `visualization.py` | 3D/2D visualization | PyVista, interactive overlay, dashboard |
| `utils.py` | Utility functions | Sequence creation, metrics, plotting, helpers |

### 📁 Root - Legacy v1.0 & Demo Files

| File | Purpose | Status |
|------|---------|--------|
| `main.py` | v1.0 single-file version | Legacy |
| `pump_geometry.py` | v1.0 geometry module | Legacy |
| `cfd_simulation.py` | v1.0 CFD module | Legacy |
| `data_generator.py` | v1.0 data generator | Legacy |
| `lstm_model.py` | v1.0 LSTM model | Legacy |
| `dynamic_fmea.py` | v1.0 FMEA | Legacy |
| `visualization.py` | v1.0 visualization | Legacy |
| `config.py` | v1.0 config | Legacy |
| `utils.py` | v1.0 utils | Legacy |
| `demo_minimal.py` | Quick demo | Working |
| `demo_no_viz.py` | Demo without viz | Working |
| `show_summary.py` | Summary display | Utility |

### 📁 Configuration & Documentation

| File | Purpose |
|------|---------|
| `requirements.txt` | Python dependencies |
| `README.md` | Full documentation v2.0 |
| `PROJECT_SUMMARY.md` | This file |

## Key Features Implemented

### ✅ Core Digital Twin
- [x] 3D parametric pump model (casing, impeller, bearing, seal)
- [x] STEP file export for CAD integration
- [x] Synthetic pressure field generation
- [x] VTK export for CFD results

### ✅ Data Generation
- [x] 4 condition simulation (Normal, Pre-Bearing, Pre-Seal, Pre-Hydraulic)
- [x] Physics-based features (TDH, efficiency, NPSH margin)
- [x] CWRU-based vibration patterns
- [x] Hybrid data generation (synthetic + public)

### ✅ Machine Learning
- [x] LSTM with Bidirectional layers
- [x] Attention mechanism
- [x] CNN-LSTM hybrid architecture
- [x] Pre-training on public datasets
- [x] Transfer learning with fine-tuning
- [x] Progressive layer unfreezing
- [x] Domain adaptation (CORAL, MMD)
- [x] Federated learning (Flower)

### ✅ Analytics
- [x] Dynamic FMEA with ML integration
- [x] RPN calculation with real-time vibration
- [x] Risk level assessment
- [x] Prescriptive recommendations

### ✅ Visualization
- [x] Interactive 3D (PyVista)
- [x] Condition-based coloring
- [x] Real-time overlay (probabilities, RPN)
- [x] 2D dashboard (matplotlib)
- [x] Screenshot export

## Usage Modes

```bash
# Generate data
python -m src.main --mode generate --use-hybrid

# Pre-train on public datasets
python -m src.main --mode pretrain

# Fine-tune on local data
python -m src.main --mode finetune --use-pretrained

# Train from scratch
python -m src.main --mode train --model-type attention

# Federated learning
python -m src.main --mode federated

# Full pipeline
python -m src.main --mode full --use-pretrained --simulate --visualize

# Legacy quick test
python demo_minimal.py
```

## Dataset Integration

| Dataset | Status | Method |
|---------|--------|--------|
| CWRU Bearing | ⚠️ Manual download | `.mat` file loader |
| Paderborn | ⚠️ Manual download | `.mat` file loader |
| NASA C-MAPSS | ✅ Auto download | Direct URL |
| AI4I 2020 | ✅ Auto download | UCI repository |

## Output Files

```
output/
├── models/
│   ├── pretrained.h5           # Pre-trained model
│   ├── lstm_model.h5           # Fine-tuned model
│   ├── scaler.pkl              # Feature scaler
│   └── label_encoder.pkl       # Label encoder
├── sensor_data.csv             # Generated data
├── pump_assembly.stp           # 3D model
├── pressure.vtk                # CFD results
├── pump_visualization.png      # 3D screenshot
├── dashboard.png               # 2D dashboard
└── logs/
    └── digital_twin.log        # Execution logs
```

## Next Steps for User

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Download datasets**: Manual download for CWRU & Paderborn
3. **Generate data**: `python -m src.main --mode generate`
4. **Run pre-training**: `python -m src.main --mode pretrain`
5. **Fine-tune**: `python -m src.main --mode finetune --use-pretrained`
6. **Visualize**: `python -m src.main --mode simulate --visualize`

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    Digital Twin System                      │
├─────────────────────────────────────────────────────────────┤
│  Data Layer                                                 │
│  ├── Synthetic Generator (Physics-based)                    │
│  ├── Public Dataset Loader (CWRU, NASA, AI4I)              │
│  └── Hybrid Data Merger                                     │
├─────────────────────────────────────────────────────────────┤
│  ML Layer                                                   │
│  ├── Pre-training (Public datasets)                        │
│  ├── Domain Adaptation (CORAL/MMD)                         │
│  ├── Transfer Learning (Fine-tuning)                       │
│  └── Federated Learning (Optional)                         │
├─────────────────────────────────────────────────────────────┤
│  Analytics Layer                                            │
│  ├── LSTM Prediction (4 classes)                           │
│  ├── Dynamic FMEA (RPN calculation)                        │
│  └── Prescriptive Recommendations                            │
├─────────────────────────────────────────────────────────────┤
│  Visualization Layer                                        │
│  ├── 3D Interactive (PyVista)                              │
│  ├── 2D Dashboard (Matplotlib)                             │
│  └── Real-time Overlay                                       │
└─────────────────────────────────────────────────────────────┘
```

## Version History

- **v2.0** (Current): Production-grade with pre-training, transfer learning, federated learning
- **v1.0** (Legacy): Basic prototype with synthetic data and LSTM

## Contact & Support

For issues or questions, please refer to README.md or create an issue in the repository.
