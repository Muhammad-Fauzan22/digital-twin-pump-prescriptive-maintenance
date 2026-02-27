# Digital Twin Prescriptive Maintenance System v2.0
## Pompa Sentrifugal Amine Reflux (CP02-241-P9011B)

Sistem Digital Twin **Production-Grade** untuk deteksi dini anomali dan pemeliharaan preskriptif pada pompa sentrifugal menggunakan **Physics-Informed Deep Learning**, **Transfer Learning**, dan **Dynamic FMEA**.

## 🚀 Fitur Utama v2.0

### Core Features
- **Model 3D Parametrik**: Casing volute, impeller 6 sudu, bearing, dan mechanical seal
- **Simulasi CFD**: Integrasi dengan OpenFOAM atau data sintetis tekanan
- **Generator Data Sintetis**: 4 kondisi (Normal, Pre-Bearing, Pre-Seal, Pre-Hydraulic)

### Machine Learning & AI
- **Model LSTM**: Klasifikasi 4 kelas dengan fitur fisika (TDH, efisiensi, NPSH)
- **Pre-training on Public Datasets**: CWRU, Paderborn, NASA C-MAPSS, AI4I
- **Transfer Learning**: Fine-tuning pada data lokal yang terbatas
- **Domain Adaptation**: CORAL/MMD untuk mengatasi distribution shift
- **Federated Learning**: Training kolaboratif dengan privacy-preserving (opsional)

### Analytics & Visualization
- **Dynamic FMEA**: Perhitungan RPN dinamis berdasarkan probabilitas model ML
- **Visualisasi 3D Interaktif**: PyVista dengan overlay informasi real-time
- **2D Dashboard**: Real-time monitoring dengan matplotlib


## Instalasi

### 1. Buat Virtual Environment

```bash
# Linux/Mac
python -m venv venv_digitaltwin
source venv_digitaltwin/bin/activate

# Windows
python -m venv venv_digitaltwin
venv_digitaltwin\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install OpenFOAM (Opsional)

Jika ingin menjalankan simulasi CFD nyata:

```bash
# Ubuntu/Debian
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key | apt-key add -"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt-get update
sudo apt-get install openfoam2112

# Windows (WSL2)
# Ikuti instruksi di: https://openfoam.org/download/windows/
```

## Struktur Proyek v2.0

```
DIGITAL TWIN/
├── src/                        # Source code utama (v2.0)
│   ├── __init__.py
│   ├── main.py                 # Orchestrator utama
│   ├── config.py               # Konfigurasi lengkap
│   ├── dataset_loader.py       # Loader CWRU, Paderborn, NASA, AI4I
│   ├── data_generator.py       # Generator data sintetis + hybrid
│   ├── pretrain.py             # Pre-training pada dataset publik
│   ├── transfer_learning.py    # Transfer learning & fine-tuning
│   ├── domain_adaptation.py    # CORAL/MMD domain adaptation
│   ├── federated.py            # Federated learning (Flower)
│   ├── lstm_model.py           # Arsitektur model LSTM
│   ├── dynamic_fmea.py         # FMEA dinamis
│   ├── pump_geometry.py        # Model 3D
│   ├── cfd_simulation.py       # Simulasi CFD
│   ├── visualization.py        # Visualisasi 3D/2D
│   └── utils.py                # Utility functions
├── datasets/                   # Dataset publik yang diunduh
├── output/                     # Output model dan hasil
│   ├── models/                 # Model terlatih
│   ├── logs/                   # Log files
│   └── *.csv, *.png, *.vtk    # Data dan visualisasi
├── requirements.txt            # Dependencies
└── README.md                   # Dokumentasi ini

# Legacy files (v1.0 - tetap tersedia)
├── pump_geometry.py
├── cfd_simulation.py
├── data_generator.py
├── lstm_model.py
├── dynamic_fmea.py
├── visualization.py
├── main.py
└── demo_*.py
```


## Penggunaan v2.0

### Setup Environment

```bash
# Buat virtual environment
python -m venv venv_digitaltwin
source venv_digitaltwin/bin/activate  # Windows: venv_digitaltwin\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Mode Operasi

#### 1. Full Pipeline (Recommended)
```bash
# Full pipeline dengan pre-training dan fine-tuning
python -m src.main --mode full --use-pretrained --simulate --visualize

# Full pipeline tanpa pre-training
python -m src.main --mode full --simulate
```

#### 2. Individual Steps
```bash
# Generate data only
python -m src.main --mode generate --use-hybrid

# Pre-train on public datasets
python -m src.main --mode pretrain

# Fine-tune on local data
python -m src.main --mode finetune --use-pretrained

# Train from scratch
python -m src.main --mode train --model-type lstm

# Federated learning
python -m src.main --mode federated

# Real-time simulation
python -m src.main --mode simulate --visualize
```

#### 3. Legacy Mode (v1.0)
```bash
# Gunakan file lama jika diperlukan
python main.py  # v1.0 single-file mode
python demo_minimal.py  # Quick demo
```


## Konfigurasi

Edit file `src/config.py` untuk mengubah parameter:

```python
# Parameter Pompa
PUMP_CONFIG = {
    'name': 'CP02-241-P9011B',
    'impeller_diameter': 200.0,      # mm
    'impeller_blades': 6,
    'design_flow': 100.0,            # m³/h
    'design_head': 50.0,             # m
}

# Parameter LSTM
LSTM_CONFIG = {
    'lookback': 96,                  # timestep
    'lstm_units_1': 64,
    'lstm_units_2': 32,
    'dropout': 0.3,
    'bidirectional': True,
    'epochs': 50,
    'batch_size': 32,
}

# Pre-training Configuration
PRETRAIN_CONFIG = {
    'enabled': True,
    'datasets': ['cwru', 'paderborn', 'nasa_cmapss', 'ai4i'],
    'public_data_fraction': 0.7,
    'pretrain_epochs': 50,
    'freeze_layers': 2,
    'fine_tune_lr': 1e-5,
}

# Federated Learning
FEDERATED_CONFIG = {
    'enabled': False,
    'num_clients': 3,
    'rounds': 5,
}

# Parameter FMEA
FMEA_CONFIG = {
    'alpha': 3,                      # bobot probabilitas
    'beta': 2,                       # bobot vibrasi
    'vibration_threshold': 7.1,      # mm/s RMS (ISO 10816)
}
```


## Output dan Hasil

Setelah menjalankan pipeline, Anda akan mendapatkan:

### Model dan Data
1. **output/models/pretrained.h5** - Model pre-trained pada dataset publik
2. **output/models/lstm_model.h5** - Model fine-tuned pada data lokal
3. **output/models/scaler.pkl** - StandardScaler untuk preprocessing
4. **output/models/label_encoder.pkl** - Label encoder untuk decode prediksi

### Data dan Visualisasi
5. **output/sensor_data.csv** - Data sensor sintetis/hybrid
6. **output/pump_assembly.stp** - Model 3D pompa (STEP format)
7. **output/pressure.vtk** - Distribusi tekanan CFD (VTK format)
8. **output/pump_visualization.png** - Screenshot visualisasi 3D
9. **output/dashboard.png** - 2D dashboard monitoring

### Logs
10. **output/logs/digital_twin.log** - Log lengkap eksekusi


## Interpretasi Hasil

### Kondisi Pompa (4 Kelas)
| Kondisi | Deskripsi | Indikator Utama |
|---------|-----------|-----------------|
| **Normal** | Operasi optimal | Vibration RMS < 4.5 mm/s, Efisiensi > 75% |
| **Pre-Bearing** | Early warning bearing | Vibration RMS ↑, Kurtosis ↑, Suhu bearing ↑ |
| **Pre-Seal** | Early warning seal | Efisiensi ↓, Fluktuasi tekanan, Kebocoran |
| **Pre-Hydraulic** | Early warning kavitasi | NPSH margin ↓, Noise frekuensi tinggi, Head ↓ |

### Dynamic RPN (Risk Priority Number)
| RPN | Risk Level | Tindakan |
|-----|------------|----------|
| **< 100** | LOW | Pemantauan rutin |
| **100-200** | MEDIUM | Perencanaan maintenance |
| **200-400** | HIGH | Tindakan segera |
| **> 400** | CRITICAL | STOP operasi! |

### Model Performance
- **Pre-training**: Model belajar representasi umum dari dataset publik
- **Fine-tuning**: Model diadaptasi ke karakteristik pompa spesifik
- **Domain Adaptation**: Mengurangi gap antara data publik dan lokal


## Dataset Publik yang Diintegrasikan

| Dataset | Sumber | Kegunaan | Format |
|---------|--------|----------|--------|
| **CWRU Bearing** | Case Western Reserve University | Kerusakan bearing lokal | .mat |
| **Paderborn** | University of Paderborn | Degradasi bertahap | .mat |
| **NASA C-MAPSS** | NASA Prognostics Center | RUL estimation | .txt |
| **AI4I 2020** | UCI ML Repository | Synthetic failure | .csv |

**Note**: Dataset CWRU dan Paderborn perlu diunduh manual karena tidak tersedia via API langsung.

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'src'"
```bash
# Jalankan dari root directory project
cd /path/to/DIGITAL_TWIN
python -m src.main --mode full
```

### Error: "pythonOCC not found"
```bash
pip install pythonocc-core
# atau
conda install -c conda-forge pythonocc-core
```

### Error: "No CWRU .mat files found"
1. Download dari: https://engineering.case.edu/bearingdatacenter
2. Letakkan di folder `datasets/cwru/`

### Error: "CUDA out of memory" (TensorFlow)
```bash
# Set environment variable sebelum run
export CUDA_VISIBLE_DEVICES=-1  # Linux/Mac
set CUDA_VISIBLE_DEVICES=-1     # Windows
```

### Error: "Flower not found" (Federated Learning)
```bash
pip install flwr
# atau nonaktifkan federated learning di config
```


## Referensi

### Dataset
- **CWRU Bearing Dataset**: https://engineering.case.edu/bearingdatacenter
- **Paderborn Bearing Dataset**: https://mb.uni-paderborn.de/kat/forschung/datacenter/bearing-datacenter/
- **NASA C-MAPSS**: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/
- **AI4I 2020**: https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset

### Standards & Guidelines
- **ISO 10816**: Mechanical vibration - Evaluation of machine vibration
- **API 610**: Centrifugal Pumps for Petroleum, Petrochemical and Natural Gas Industries
- **FMEA AIAG-VDA**: Failure Mode and Effects Analysis

### Libraries
- **TensorFlow**: https://www.tensorflow.org/
- **PyVista**: https://docs.pyvista.org/
- **Flower (Federated Learning)**: https://flower.dev/
- **pythonOCC**: https://github.com/tpaviot/pythonocc-core

## Changelog

### v2.0 (Production-Grade)
- ✅ Pre-training on public datasets
- ✅ Transfer learning & fine-tuning
- ✅ Domain adaptation (CORAL/MMD)
- ✅ Federated learning support
- ✅ Hybrid data generation
- ✅ Modular architecture
- ✅ Enhanced visualization

### v1.0 (Prototype)
- ✅ Basic LSTM model
- ✅ Synthetic data generation
- ✅ 3D visualization
- ✅ Dynamic FMEA

## Kontak dan Support

Untuk pertanyaan teknis atau bug report, silakan buat issue di repository.

## Lisensi

MIT License - Free for academic and commercial use.

---
**Catatan**: Sistem ini menggunakan data sintetis dan publik untuk demonstrasi. Untuk implementasi produksi, gunakan data sensor aktual dari pompa dan sesuaikan parameter sesuai kondisi operasional.
