"""
dataset_loader.py
=================
Modul untuk mengunduh, memuat, dan menyeragamkan dataset publik.
Mendukung: CWRU, Paderborn, NASA C-MAPSS, AI4I 2020
"""

import os
import re
import requests
import zipfile
import numpy as np
import pandas as pd
import scipy.io
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from urllib.parse import urljoin
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

try:
    from .config import DATASETS_DIR, DATASET_URLS, SENSOR_CONFIG
except ImportError:
    from src.config import DATASETS_DIR, DATASET_URLS, SENSOR_CONFIG


logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Kelas untuk mengelola pengunduhan dan pemuatan dataset publik.
    Setiap dataset memiliki metode load sendiri yang mengembalikan DataFrame dengan kolom standar.
    """
    
    def __init__(self, data_dir: str = None):
        """
        Inisialisasi DatasetLoader.
        
        Parameters:
        -----------
        data_dir : str
            Direktori untuk menyimpan dataset (default: ./datasets)
        """
        self.data_dir = Path(data_dir) if data_dir else DATASETS_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories for each dataset
        self.cwru_dir = self.data_dir / 'cwru'
        self.paderborn_dir = self.data_dir / 'paderborn'
        self.nasa_dir = self.data_dir / 'nasa_cmapss'
        self.ai4i_dir = self.data_dir / 'ai4i'
        
        for dir_path in [self.cwru_dir, self.paderborn_dir, self.nasa_dir, self.ai4i_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DatasetLoader initialized. Data directory: {self.data_dir}")
    
    def _download_file(self, url: str, dest_path: Path, chunk_size: int = 8192) -> bool:
        """
        Download file dengan progress bar.
        
        Parameters:
        -----------
        url : str
            URL file yang akan diunduh
        dest_path : Path
            Path tujuan penyimpanan
        chunk_size : int
            Ukuran chunk untuk download
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        try:
            if dest_path.exists():
                logger.info(f"File already exists: {dest_path}")
                return True
            
            logger.info(f"Downloading {url}...")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(dest_path, 'wb') as f:
                if total_size > 0:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc=dest_path.name) as pbar:
                        for chunk in response.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                else:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
            
            logger.info(f"Downloaded successfully: {dest_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading {url}: {str(e)}")
            return False
    
    # =========================================================================
    # CWRU BEARING DATASET
    # =========================================================================
    
    def download_cwru(self, force: bool = False) -> bool:
        """
        Unduh dataset CWRU dari repositori resmi.
        Note: CWRU tidak menyediakan API langsung, file harus diunduh manual
        atau menggunakan mirror.
        
        Parameters:
        -----------
        force : bool
            Force re-download jika file sudah ada
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        logger.info("CWRU dataset requires manual download from: https://engineering.case.edu/bearingdatacenter")
        logger.info(f"Please download .mat files and place them in: {self.cwru_dir}")
        
        # Create a README with instructions
        readme_path = self.cwru_dir / 'README.txt'
        if not readme_path.exists() or force:
            with open(readme_path, 'w') as f:
                f.write("""CWRU Bearing Dataset Download Instructions
==========================================

1. Visit: https://engineering.case.edu/bearingdatacenter
2. Download the following files:
   - Normal: 97.mat, 98.mat, 99.mat, 100.mat
   - 0.007" Inner Race: 105.mat, 106.mat, 107.mat, 108.mat
   - 0.007" Ball: 118.mat, 119.mat, 120.mat, 121.mat
   - 0.007" Outer Race: 130.mat, 131.mat, 132.mat, 133.mat
   - 0.014" and 0.021" faults for various conditions

3. Place all .mat files in this directory.

4. The loader will automatically detect and load them.

Note: Dataset is provided by Case Western Reserve University.
""")
        
        # Check if files exist
        mat_files = list(self.cwru_dir.glob('*.mat'))
        if len(mat_files) > 0:
            logger.info(f"Found {len(mat_files)} CWRU .mat files")
            return True
        else:
            logger.warning("No CWRU .mat files found. Please download manually.")
            return False
    
    def load_cwru(self, fault_diameter: Optional[float] = None, 
                  load: Optional[int] = None) -> pd.DataFrame:
        """
        Memuat data getaran CWRU.
        
        Parameters:
        -----------
        fault_diameter : float, optional
            Diameter fault dalam inch (0.007, 0.014, 0.021) atau None untuk semua
        load : int, optional
            Beban motor HP (0, 1, 2, 3) atau None untuk semua
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan kolom standar:
            ['vibration', 'rpm', 'load', 'fault_type', 'fault_diameter', 
             'sampling_rate', 'dataset_source']
        """
        logger.info("Loading CWRU dataset...")
        
        mat_files = list(self.cwru_dir.glob('*.mat'))
        if len(mat_files) == 0:
            logger.error("No CWRU .mat files found. Run download_cwru() first.")
            return pd.DataFrame()
        
        data_list = []
        
        for mat_file in mat_files:
            try:
                mat_data = scipy.io.loadmat(mat_file)
                
                # Extract filename info
                filename = mat_file.stem
                
                # Parse filename to get metadata
                # Format: [fault_type][fault_size][load] or just number for normal
                metadata = self._parse_cwru_filename(filename)
                
                # Filter by fault_diameter if specified
                if fault_diameter is not None:
                    if metadata.get('fault_diameter') != fault_diameter:
                        continue
                
                # Filter by load if specified
                if load is not None:
                    if metadata.get('load') != load:
                        continue
                
                # Extract vibration data
                # CWRU structure: 'X[number]_DE_time' or 'X[number]_FE_time'
                for key in mat_data.keys():
                    if '_DE_time' in key or '_FE_time' in key:
                        vibration = mat_data[key].flatten()
                        
                        # Create DataFrame
                        df_temp = pd.DataFrame({
                            'vibration': vibration,
                            'rpm': metadata.get('rpm', 1797),  # Default RPM
                            'load': metadata.get('load', 0),
                            'fault_type': metadata.get('fault_type', 'normal'),
                            'fault_diameter': metadata.get('fault_diameter', 0.0),
                            'sampling_rate': 12000 if '_DE_time' in key else 48000,
                            'dataset_source': 'cwru',
                            'sensor_location': 'DE' if '_DE_time' in key else 'FE',
                        })
                        
                        data_list.append(df_temp)
                        break
                
            except Exception as e:
                logger.warning(f"Error loading {mat_file}: {str(e)}")
                continue
        
        if len(data_list) == 0:
            logger.warning("No CWRU data loaded")
            return pd.DataFrame()
        
        df = pd.concat(data_list, ignore_index=True)
        logger.info(f"Loaded CWRU dataset: {len(df)} samples")
        
        return df
    
    def _parse_cwru_filename(self, filename: str) -> Dict:
        """
        Parse CWRU filename to extract metadata.
        
        Parameters:
        -----------
        filename : str
            Nama file tanpa extension
            
        Returns:
        --------
        metadata : dict
            Dictionary dengan informasi fault type, diameter, load, rpm
        """
        metadata = {
            'fault_type': 'normal',
            'fault_diameter': 0.0,
            'load': 0,
            'rpm': 1797,
        }
        
        # Normal data (just numbers)
        if filename.isdigit():
            metadata['fault_type'] = 'normal'
            # Determine RPM based on file number ranges
            num = int(filename)
            if 97 <= num <= 100:
                metadata['rpm'] = 1797
            elif num <= 103:
                metadata['rpm'] = 1772
            elif num <= 106:
                metadata['rpm'] = 1750
            else:
                metadata['rpm'] = 1730
            return metadata
        
        # Fault data format: [type][size][load]
        # Types: IR (Inner Race), B (Ball), OR (Outer Race)
        # Sizes: 7, 14, 21 (representing 0.007", 0.014", 0.021")
        # Loads: 0, 1, 2, 3
        
        patterns = [
            (r'IR(\d+)_(\d+)', 'inner_race'),
            (r'B(\d+)_(\d+)', 'ball'),
            (r'OR(\d+)@6_(\d+)', 'outer_race_6'),
            (r'OR(\d+)@3_(\d+)', 'outer_race_3'),
            (r'OR(\d+)@12_(\d+)', 'outer_race_12'),
        ]
        
        for pattern, fault_type in patterns:
            match = re.match(pattern, filename)
            if match:
                size_code = int(match.group(1))
                load = int(match.group(2))
                
                metadata['fault_type'] = fault_type
                metadata['fault_diameter'] = size_code / 1000.0  # Convert to inches
                metadata['load'] = load
                
                # RPM mapping based on load
                rpm_map = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
                metadata['rpm'] = rpm_map.get(load, 1797)
                
                break
        
        return metadata
    
    # =========================================================================
    # PADERBORN BEARING DATASET
    # =========================================================================
    
    def download_paderborn(self, force: bool = False) -> bool:
        """
        Unduh dataset Paderborn University Bearing.
        
        Parameters:
        -----------
        force : bool
            Force re-download
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        logger.info("Paderborn dataset requires manual download from: https://mb.uni-paderborn.de/kat/forschung/datacenter/bearing-datacenter/")
        logger.info(f"Please download .mat files and place them in: {self.paderborn_dir}")
        
        # Create README
        readme_path = self.paderborn_dir / 'README.txt'
        if not readme_path.exists() or force:
            with open(readme_path, 'w') as f:
                f.write("""Paderborn University Bearing Dataset Download Instructions
=========================================================

1. Visit: https://mb.uni-paderborn.de/kat/forschung/datacenter/bearing-datacenter/
2. Download the following files:
   - K001.mat, K002.mat, K003.mat, K004.mat, K005.mat (Healthy)
   - KA01.mat, KA02.mat, KA03.mat, KA04.mat, KA05.mat (Artificial damage)
   - KI01.mat, KI02.mat, KI03.mat, KI04.mat, KI05.mat, KI06.mat, KI07.mat, KI08.mat (Real damage)

3. Place all .mat files in this directory.

Note: Dataset is provided by Paderborn University, Germany.
""")
        
        mat_files = list(self.paderborn_dir.glob('*.mat'))
        if len(mat_files) > 0:
            logger.info(f"Found {len(mat_files)} Paderborn .mat files")
            return True
        else:
            logger.warning("No Paderborn .mat files found. Please download manually.")
            return False
    
    def load_paderborn(self, condition: Optional[str] = None) -> pd.DataFrame:
        """
        Memuat data bearing Paderborn.
        
        Parameters:
        -----------
        condition : str, optional
            'healthy', 'artificial', 'real_damage', atau None untuk semua
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan kolom standar:
            ['vibration_current', 'vibration_voltage', 'rpm', 'load_torque',
             'temperature', 'condition', 'sampling_rate', 'dataset_source']
        """
        logger.info("Loading Paderborn dataset...")
        
        mat_files = list(self.paderborn_dir.glob('*.mat'))
        if len(mat_files) == 0:
            logger.error("No Paderborn .mat files found. Run download_paderborn() first.")
            return pd.DataFrame()
        
        data_list = []
        
        for mat_file in mat_files:
            try:
                mat_data = scipy.io.loadmat(mat_file)
                filename = mat_file.stem
                
                # Determine condition from filename
                if filename.startswith('K0'):
                    file_condition = 'healthy'
                elif filename.startswith('KA'):
                    file_condition = 'artificial'
                elif filename.startswith('KI'):
                    file_condition = 'real_damage'
                else:
                    file_condition = 'unknown'
                
                # Filter by condition if specified
                if condition is not None and file_condition != condition:
                    continue
                
                # Extract data
                # Paderborn structure: 'Y' contains [vibration_current, vibration_voltage]
                if 'Y' in mat_data:
                    y_data = mat_data['Y']
                    if y_data.shape[1] >= 2:
                        vibration_current = y_data[:, 0]
                        vibration_voltage = y_data[:, 1]
                    else:
                        vibration_current = y_data.flatten()
                        vibration_voltage = np.zeros_like(vibration_current)
                else:
                    # Try other common variable names
                    for key in ['vibration', 'data', 'X']:
                        if key in mat_data:
                            data = mat_data[key]
                            if len(data.shape) > 1:
                                vibration_current = data[:, 0]
                                vibration_voltage = data[:, 1] if data.shape[1] > 1 else np.zeros_like(vibration_current)
                            else:
                                vibration_current = data.flatten()
                                vibration_voltage = np.zeros_like(vibration_current)
                            break
                
                # Create DataFrame
                n_samples = len(vibration_current)
                df_temp = pd.DataFrame({
                    'vibration_current': vibration_current,
                    'vibration_voltage': vibration_voltage,
                    'rpm': np.full(n_samples, 1500),  # Nominal RPM
                    'load_torque': np.full(n_samples, 0.7),  # Nominal torque
                    'temperature': np.full(n_samples, 45),  # Estimated
                    'condition': file_condition,
                    'sampling_rate': 64000,
                    'dataset_source': 'paderborn',
                    'filename': filename,
                })
                
                data_list.append(df_temp)
                
            except Exception as e:
                logger.warning(f"Error loading {mat_file}: {str(e)}")
                continue
        
        if len(data_list) == 0:
            logger.warning("No Paderborn data loaded")
            return pd.DataFrame()
        
        df = pd.concat(data_list, ignore_index=True)
        logger.info(f"Loaded Paderborn dataset: {len(df)} samples")
        
        return df
    
    # =========================================================================
    # NASA C-MAPSS DATASET
    # =========================================================================
    
    def download_nasa_cmapss(self, force: bool = False) -> bool:
        """
        Unduh dataset NASA C-MAPSS dari NASA Prognostics Center of Excellence.
        
        Parameters:
        -----------
        force : bool
            Force re-download
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        base_url = "https://ti.arc.nasa.gov/c/6/"
        
        logger.info("Downloading NASA C-MAPSS dataset...")
        
        all_success = True
        for filename in DATASET_URLS['nasa_cmapss']['files']:
            url = urljoin(base_url, filename)
            dest_path = self.nasa_dir / filename
            
            if not self._download_file(url, dest_path):
                all_success = False
        
        return all_success
    
    def load_nasa_cmapss(self, subset: str = 'FD001') -> pd.DataFrame:
        """
        Memuat data NASA C-MAPSS untuk prediksi RUL.
        
        Parameters:
        -----------
        subset : str
            'FD001', 'FD002', 'FD003', atau 'FD004'
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan kolom:
            ['unit', 'cycle', 'setting1', 'setting2', 'setting3',
             'sensor1'...'sensor21', 'rul', 'dataset_source']
        """
        logger.info(f"Loading NASA C-MAPSS subset {subset}...")
        
        train_file = self.nasa_dir / f'train_{subset}.txt'
        test_file = self.nasa_dir / f'test_{subset}.txt'
        rul_file = self.nasa_dir / f'RUL_{subset}.txt'
        
        if not train_file.exists():
            logger.error(f"Train file not found: {train_file}")
            return pd.DataFrame()
        
        # Load training data
        try:
            train_data = pd.read_csv(train_file, sep='\\s+', header=None)
            train_data.columns = ['unit', 'cycle', 'setting1', 'setting2', 'setting3'] + \
                                [f'sensor{i}' for i in range(1, 22)]
        except Exception as e:
            logger.error(f"Error loading train file: {str(e)}")
            return pd.DataFrame()
        
        # Calculate RUL for training data
        # RUL = max_cycle - current_cycle for each unit
        max_cycles = train_data.groupby('unit')['cycle'].max()
        train_data['rul'] = train_data.apply(
            lambda row: max_cycles[row['unit']] - row['cycle'], axis=1
        )
        
        train_data['dataset_source'] = f'nasa_cmapss_{subset}'
        train_data['data_type'] = 'train'
        
        logger.info(f"Loaded NASA C-MAPSS {subset}: {len(train_data)} samples")
        
        return train_data
    
    # =========================================================================
    # AI4I 2020 DATASET
    # =========================================================================
    
    def download_ai4i(self, force: bool = False) -> bool:
        """
        Unduh AI4I 2020 Predictive Maintenance Dataset dari UCI.
        
        Parameters:
        -----------
        force : bool
            Force re-download
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
        dest_path = self.ai4i_dir / 'ai4i2020.csv'
        
        return self._download_file(url, dest_path)
    
    def load_ai4i(self) -> pd.DataFrame:
        """
        Memuat AI4I 2020 dataset.
        
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan kolom standar
        """
        logger.info("Loading AI4I 2020 dataset...")
        
        csv_file = self.ai4i_dir / 'ai4i2020.csv'
        
        if not csv_file.exists():
            logger.error(f"AI4I file not found: {csv_file}")
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(csv_file)
            
            # Rename columns to standard format
            column_mapping = {
                'UDI': 'udi',
                'Product ID': 'product_id',
                'Type': 'type',
                'Air temperature [K]': 'air_temp_k',
                'Process temperature [K]': 'process_temp_k',
                'Rotational speed [rpm]': 'rpm',
                'Torque [Nm]': 'torque',
                'Tool wear [min]': 'tool_wear',
                'Machine failure': 'machine_failure',
                'TWF': 'twf',
                'HDF': 'hdf',
                'PWF': 'pwf',
                'OSF': 'osf',
                'RNF': 'rnf',
            }
            
            df = df.rename(columns=column_mapping)
            df['dataset_source'] = 'ai4i'
            
            logger.info(f"Loaded AI4I dataset: {len(df)} samples")
            return df
            
        except Exception as e:
            logger.error(f"Error loading AI4I: {str(e)}")
            return pd.DataFrame()
    
    # =========================================================================
    # UNIFIED DATASET LOADER
    # =========================================================================
    
    def get_unified_dataset(self, dataset_names: List[str], 
                           resample_rate: Optional[int] = None) -> pd.DataFrame:
        """
        Memuat beberapa dataset dan menyatukannya ke dalam format umum.
        
        Parameters:
        -----------
        dataset_names : list
            List nama dataset: ['cwru', 'paderborn', 'nasa_cmapss', 'ai4i']
        resample_rate : int, optional
            Target sampling rate untuk resampling
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame gabungan dengan format standar
        """
        logger.info(f"Loading unified dataset: {', '.join(dataset_names)}")
        
        all_data = []
        
        for dataset_name in dataset_names:
            if dataset_name == 'cwru':
                df = self.load_cwru()
            elif dataset_name == 'paderborn':
                df = self.load_paderborn()
            elif dataset_name == 'nasa_cmapss':
                # Load all subsets
                dfs = []
                for subset in ['FD001', 'FD002', 'FD003', 'FD004']:
                    df_subset = self.load_nasa_cmapss(subset)
                    if len(df_subset) > 0:
                        dfs.append(df_subset)
                df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
            elif dataset_name == 'ai4i':
                df = self.load_ai4i()
            else:
                logger.warning(f"Unknown dataset: {dataset_name}")
                continue
            
            if len(df) > 0:
                all_data.append(df)
        
        if len(all_data) == 0:
            logger.error("No datasets loaded")
            return pd.DataFrame()
        
        # Combine all datasets
        unified_df = pd.concat(all_data, ignore_index=True)
        
        logger.info(f"Unified dataset loaded: {len(unified_df)} total samples")
        logger.info(f"Sources: {unified_df['dataset_source'].value_counts().to_dict()}")
        
        return unified_df
    
    def download_all(self, force: bool = False) -> Dict[str, bool]:
        """
        Download all available datasets.
        
        Parameters:
        -----------
        force : bool
            Force re-download
            
        Returns:
        --------
        results : dict
            Dictionary dengan status download untuk setiap dataset
        """
        results = {
            'cwru': self.download_cwru(force),
            'paderborn': self.download_paderborn(force),
            'nasa_cmapss': self.download_nasa_cmapss(force),
            'ai4i': self.download_ai4i(force),
        }
        
        logger.info("Download summary:")
        for dataset, success in results.items():
            status = "✓" if success else "✗"
            logger.info(f"  {status} {dataset}")
        
        return results


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def create_synthetic_from_public(public_df: pd.DataFrame, 
                                  target_samples: int = 10000) -> pd.DataFrame:
    """
    Create synthetic pump data based on patterns from public datasets.
    Uses statistical matching to generate realistic synthetic data.
    
    Parameters:
    -----------
    public_df : pd.DataFrame
        Public dataset to learn from
    target_samples : int
        Number of synthetic samples to generate
        
    Returns:
    --------
    synthetic_df : pd.DataFrame
        Synthetic data matching public dataset statistics
    """
    logger.info(f"Creating {target_samples} synthetic samples from public data...")
    
    # This is a placeholder for more sophisticated synthetic data generation
    # In production, this would use GANs or advanced statistical models
    
    synthetic_data = []
    
    # Group by condition/fault type
    if 'fault_type' in public_df.columns:
        groups = public_df.groupby('fault_type')
    elif 'condition' in public_df.columns:
        groups = public_df.groupby('condition')
    else:
        groups = [('all', public_df)]
    
    samples_per_group = target_samples // len(groups)
    
    for name, group in groups:
        # Calculate statistics
        numeric_cols = group.select_dtypes(include=[np.number]).columns
        
        means = group[numeric_cols].mean()
        stds = group[numeric_cols].std()
        
        # Generate synthetic data
        synthetic = pd.DataFrame()
        for col in numeric_cols:
            synthetic[col] = np.random.normal(means[col], stds[col], samples_per_group)
        
        # Add categorical columns
        for col in group.columns:
            if col not in numeric_cols:
                synthetic[col] = name if col in ['fault_type', 'condition'] else group[col].iloc[0]
        
        synthetic['synthetic'] = True
        synthetic['dataset_source'] = 'synthetic_from_public'
        
        synthetic_data.append(synthetic)
    
    synthetic_df = pd.concat(synthetic_data, ignore_index=True)
    
    logger.info(f"Created {len(synthetic_df)} synthetic samples")
    
    return synthetic_df


if __name__ == "__main__":
    # Test the loader
    logging.basicConfig(level=logging.INFO)
    
    loader = DatasetLoader()
    
    # Download all datasets
    results = loader.download_all()
    
    # Load unified dataset
    df = loader.get_unified_dataset(['nasa_cmapss', 'ai4i'])
    
    print(f"\nLoaded {len(df)} samples")
    print(f"Columns: {list(df.columns)}")
    print(f"\nDataset sources:")
    print(df['dataset_source'].value_counts())
