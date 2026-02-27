"""
data_generator.py
=================
Modul untuk menghasilkan data sensor sintetis pompa sentrifugal.
4 kondisi: Normal, Pre-Bearing, Pre-Seal, Pre-Hydraulic (kavitasi)
Fitur: vibrasi, tekanan, suhu, arus, TDH, efisiensi, NPSH margin

Output: DataFrame dengan data time series
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import signal
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings('ignore')

try:
    from .config import (
        PUMP_CONFIG,
        SENSOR_CONFIG,
        PRETRAIN_CONFIG,
        OUTPUT_DIR
    )
    from .dataset_loader import DatasetLoader, create_synthetic_from_public
except ImportError:
    from src.config import (
        PUMP_CONFIG,
        SENSOR_CONFIG,
        PRETRAIN_CONFIG,
        OUTPUT_DIR
    )
    from src.dataset_loader import DatasetLoader, create_synthetic_from_public


# Setup logging
import logging
logger = logging.getLogger(__name__)


class SensorDataGenerator:
    """
    Generator data sensor sintetis untuk pompa sentrifugal.
    Berbasis karakteristik dataset CWRU bearing dengan modifikasi.
    """
    
    # Konstanta fisika dan parameter pompa
    GRAVITY = 9.81  # m/s²
    WATER_DENSITY = 1000  # kg/m³
    
    def __init__(self,
                 sampling_rate: float = 1000.0,  # Hz
                 duration: float = 3600.0,       # seconds (1 hour)
                 pump_power: float = 15.0,       # kW
                 pump_rpm: float = 2950.0,       # RPM
                 design_flow: float = 100.0,     # m³/h
                 design_head: float = 50.0,      # m
                 suction_pressure: float = 0.5,  # bar (gauge)
                 discharge_pressure: float = 5.0):  # bar (gauge)
        """
        Inisialisasi parameter generator data.
        
        Parameters:
        -----------
        sampling_rate : float
            Frekuensi sampling sensor (Hz)
        duration : float
            Durasi data yang dihasilkan (detik)
        pump_power : float
            Daya motor pompa (kW)
        pump_rpm : float
            Kecepatan putar pompa (RPM)
        design_flow : float
            Debit desain (m³/h)
        design_head : float
            Head desain (m)
        suction_pressure : float
            Tekanan hisap (bar gauge)
        discharge_pressure : float
            Tekanan discharge (bar gauge)
        """
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.pump_power = pump_power * 1000  # Convert to W
        self.pump_rpm = pump_rpm
        self.design_flow = design_flow
        self.design_head = design_head
        self.suction_pressure = suction_pressure * 1e5  # Convert to Pa
        self.discharge_pressure = discharge_pressure * 1e5  # Convert to Pa
        
        # Calculate derived parameters
        self.omega = 2 * np.pi * pump_rpm / 60  # rad/s
        self.shaft_freq = pump_rpm / 60  # Hz
        self.blade_pass_freq = self.shaft_freq * 6  # 6 blades
        
        # Time array
        self.time = np.arange(0, duration, 1/sampling_rate)
        self.n_samples = len(self.time)
        
        logger.info(f"SensorDataGenerator initialized: {self.n_samples} samples @ {sampling_rate} Hz")
        logger.info(f"Duration: {duration/60:.1f} minutes")
        logger.info(f"Shaft frequency: {self.shaft_freq:.2f} Hz")
        logger.info(f"Blade pass frequency: {self.blade_pass_freq:.2f} Hz")
    
    def _generate_base_vibration(self, 
                                  condition: str,
                                  snr_db: float = 20.0) -> np.ndarray:
        """
        Menghasilkan sinyal getaran dasar dengan karakteristik bearing.
        
        Parameters:
        -----------
        condition : str
            Kondisi pompa ('normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic')
        snr_db : float
            Signal-to-noise ratio (dB)
            
        Returns:
        --------
        vibration : np.ndarray
            Sinyal getaran (mm/s)
        """
        np.random.seed(42)  # For reproducibility
        
        # Base signal - white noise
        noise = np.random.normal(0, 1, self.n_samples)
        
        # Shaft rotation frequency component
        shaft_component = 2.0 * np.sin(2 * np.pi * self.shaft_freq * self.time)
        
        # Blade pass frequency component
        blade_component = 0.5 * np.sin(2 * np.pi * self.blade_pass_freq * self.time)
        
        # Bearing characteristic frequencies (simplified)
        # BPFO (Ball Pass Frequency Outer) ~ 3.585 * shaft_freq
        bpfo = 3.585 * self.shaft_freq
        bpfo_component = 0.3 * np.sin(2 * np.pi * bpfo * self.time)
        
        # BPFI (Ball Pass Frequency Inner) ~ 5.415 * shaft_freq
        bpfi = 5.415 * self.shaft_freq
        bpfi_component = 0.2 * np.sin(2 * np.pi * bpfi * self.time)
        
        # BSF (Ball Spin Frequency) ~ 2.357 * shaft_freq
        bsf = 2.357 * self.shaft_freq
        bsf_component = 0.15 * np.sin(2 * np.pi * bsf * self.time)
        
        # Combine components based on condition
        if condition == 'normal':
            # Low amplitude, dominated by shaft and blade pass
            vibration = (0.5 * shaft_component + 
                        0.3 * blade_component + 
                        0.1 * bpfo_component +
                        0.05 * noise)
            base_rms = 2.0  # mm/s
            
        elif condition == 'pre_bearing':
            # Increasing bearing defect frequencies
            # Add modulation for inner race defect
            modulation = 1 + 0.5 * np.sin(2 * np.pi * self.shaft_freq * self.time)
            bpfi_modulated = bpfi_component * modulation
            
            vibration = (shaft_component + 
                        0.5 * blade_component + 
                        0.8 * bpfo_component +
                        bpfi_modulated +
                        0.3 * bsf_component +
                        0.1 * noise)
            base_rms = 4.5  # mm/s
            
        elif condition == 'pre_seal':
            # Random impulses from seal leakage
            # Add high frequency noise
            hf_noise = signal.filtfilt(*signal.butter(4, 0.3, 'high'), noise)
            
            # Occasional impulses
            impulse_prob = 0.001
            impulses = np.random.poisson(impulse_prob, self.n_samples) * np.random.normal(0, 3, self.n_samples)
            
            vibration = (0.7 * shaft_component + 
                        0.4 * blade_component + 
                        0.3 * bpfo_component +
                        0.2 * hf_noise +
                        impulses +
                        0.1 * noise)
            base_rms = 3.5  # mm/s
            
        elif condition == 'pre_hydraulic':
            # Cavitation - high frequency broadband noise
            # Random pulses from bubble collapse
            
            # Broadband high frequency
            hf_noise = signal.filtfilt(*signal.butter(4, [0.2, 0.4], 'band'), noise)
            
            # Cavitation pulses (Poisson process)
            pulse_rate = 0.01
            pulses = np.zeros(self.n_samples)
            pulse_times = np.random.poisson(pulse_rate * self.sampling_rate, 
                                           int(self.duration * pulse_rate * 2))
            for pt in pulse_times:
                if 0 <= pt < self.n_samples:
                    pulse_width = int(0.001 * self.sampling_rate)  # 1ms pulse
                    pulses[pt:min(pt+pulse_width, self.n_samples)] = np.random.exponential(2)
            
            vibration = (0.8 * shaft_component + 
                        0.6 * blade_component + 
                        0.5 * hf_noise +
                        pulses +
                        0.15 * noise)
            base_rms = 5.5  # mm/s
            
        else:
            raise ValueError(f"Unknown condition: {condition}")
        
        # Scale to target RMS
        current_rms = np.sqrt(np.mean(vibration**2))
        vibration = vibration * (base_rms / current_rms)
        
        # Add time-varying degradation trend for pre-fault conditions
        if condition != 'normal':
            # Exponential degradation trend
            degradation = np.exp(self.time / (self.duration * 2))
            degradation = 1 + 0.3 * (degradation - degradation[0]) / (degradation[-1] - degradation[0])
            vibration = vibration * degradation
        
        return vibration
    
    def _calculate_tdh(self, 
                       suction_pressure: np.ndarray,
                       discharge_pressure: np.ndarray,
                       flow_rate: np.ndarray) -> np.ndarray:
        """
        Menghitung Total Dynamic Head (TDH).
        
        TDH = (P_discharge - P_suction) / (ρ * g) + (v_discharge² - v_suction²) / (2 * g)
        
        Parameters:
        -----------
        suction_pressure : np.ndarray
            Tekanan hisap (Pa)
        discharge_pressure : np.ndarray
            Tekanan discharge (Pa)
        flow_rate : np.ndarray
            Debit aliran (m³/h)
            
        Returns:
        --------
        tdh : np.ndarray
            Total Dynamic Head (m)
        """
        # Pressure head
        pressure_head = (discharge_pressure - suction_pressure) / (self.WATER_DENSITY * self.GRAVITY)
        
        # Velocity head (simplified - assuming constant pipe diameter)
        flow_m3s = flow_rate / 3600  # Convert to m³/s
        velocity = flow_m3s / (np.pi * (0.05**2))  # Assuming 50mm pipe
        velocity_head = velocity**2 / (2 * self.GRAVITY)
        
        tdh = pressure_head + velocity_head
        
        return tdh
    
    def _calculate_efficiency(self, 
                             flow_rate: np.ndarray,
                             tdh: np.ndarray,
                             current: np.ndarray,
                             voltage: float = 380.0,
                             power_factor: float = 0.85) -> np.ndarray:
        """
        Menghitung efisiensi pompa.
        
        η = (ρ * g * Q * H) / P_input
        
        Parameters:
        -----------
        flow_rate : np.ndarray
            Debit aliran (m³/h)
        tdh : np.ndarray
            Total Dynamic Head (m)
        current : np.ndarray
            Arus motor (A)
        voltage : float
            Tegangan motor (V)
        power_factor : float
            Power factor motor
            
        Returns:
        --------
        efficiency : np.ndarray
            Efisiensi pompa (0-1)
        """
        # Hydraulic power (W)
        flow_m3s = flow_rate / 3600
        hydraulic_power = self.WATER_DENSITY * self.GRAVITY * flow_m3s * tdh
        
        # Input electrical power (W)
        # Assuming 3-phase motor: P = √3 * V * I * PF
        input_power = np.sqrt(3) * voltage * current * power_factor
        
        # Efficiency
        efficiency = hydraulic_power / np.maximum(input_power, 1)  # Avoid division by zero
        
        # Clamp to realistic range
        efficiency = np.clip(efficiency, 0.1, 0.95)
        
        return efficiency
    
    def _calculate_npsh_available(self,
                                   suction_pressure: np.ndarray,
                                   vapor_pressure: float = 2338.0,
                                   suction_height: float = 3.0) -> np.ndarray:
        """
        Menghitung NPSH available.
        
        NPSHa = (P_suction / ρg) + (v² / 2g) - (P_vapor / ρg) - h_suction
        
        Parameters:
        -----------
        suction_pressure : np.ndarray
            Tekanan hisap (Pa)
        vapor_pressure : float
            Tekanan uap air (Pa) - default untuk 20°C
        suction_height : float
            Ketinggian hisap (m)
            
        Returns:
        --------
        npsha : np.ndarray
            NPSH available (m)
        """
        # Pressure head at suction
        pressure_head = suction_pressure / (self.WATER_DENSITY * self.GRAVITY)
        
        # Vapor pressure head
        vapor_head = vapor_pressure / (self.WATER_DENSITY * self.GRAVITY)
        
        # NPSH available
        npsha = pressure_head - vapor_head - suction_height
        
        return npsha
    
    def generate_condition_data(self, 
                                condition: str,
                                n_samples: Optional[int] = None) -> pd.DataFrame:
        """
        Menghasilkan dataset untuk satu kondisi operasi.
        
        Parameters:
        -----------
        condition : str
            Kondisi pompa ('normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic')
        n_samples : int, optional
            Jumlah sampel (default: gunakan nilai dari __init__)
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan kolom sensor
        """
        if n_samples is None:
            n_samples = self.n_samples
        
        logger.info(f"Generating data for condition: {condition}")
        
        # Generate base vibration signal
        vibration = self._generate_base_vibration(condition)
        
        # Calculate vibration features
        # RMS (Root Mean Square)
        window_size = int(10 * self.sampling_rate)  # 10-second windows
        vibration_rms = pd.Series(vibration**2).rolling(window=window_size, min_periods=1).mean().values**0.5
        
        # Kurtosis (measure of impulsiveness)
        vibration_kurtosis = pd.Series(vibration).rolling(window=window_size, min_periods=1).apply(
            lambda x: kurtosis(x, fisher=True), raw=True
        ).fillna(3).values
        
        # Skewness
        vibration_skewness = pd.Series(vibration).rolling(window=window_size, min_periods=1).apply(
            lambda x: skew(x), raw=True
        ).fillna(0).values
        
        # Generate pressure signals with condition-specific characteristics
        if condition == 'normal':
            suction_p = self.suction_pressure + np.random.normal(0, 500, n_samples)
            discharge_p = self.discharge_pressure + np.random.normal(0, 1000, n_samples)
            flow_rate = self.design_flow + np.random.normal(0, 2, n_samples)
            
        elif condition == 'pre_bearing':
            # Slight pressure fluctuations due to vibration
            suction_p = self.suction_pressure + np.random.normal(0, 800, n_samples)
            discharge_p = self.discharge_pressure + np.random.normal(0, 1500, n_samples)
            flow_rate = self.design_flow + np.random.normal(0, 3, n_samples)
            
        elif condition == 'pre_seal':
            # Pressure drop due to seal leakage
            leakage_factor = 1 + np.exp(self.time / (self.duration * 1.5)) * 0.05
            discharge_p = (self.discharge_pressure / leakage_factor + 
                          np.random.normal(0, 2000, n_samples))
            suction_p = self.suction_pressure + np.random.normal(0, 1000, n_samples)
            flow_rate = self.design_flow * (1 - 0.05 * (leakage_factor - 1)) + np.random.normal(0, 4, n_samples)
            
        elif condition == 'pre_hydraulic':
            # Pressure fluctuations due to cavitation
            cavitation_noise = np.random.exponential(2000, n_samples) * (np.random.random(n_samples) < 0.01)
            discharge_p = (self.discharge_pressure * (1 - 0.1 * np.exp(self.time / (self.duration * 2))) + 
                          np.random.normal(0, 3000, n_samples) - cavitation_noise)
            suction_p = self.suction_pressure + np.random.normal(0, 1500, n_samples)
            flow_rate = self.design_flow * (1 - 0.08 * np.exp(self.time / (self.duration * 2))) + np.random.normal(0, 5, n_samples)
        
        # Clamp pressures and flow to realistic values
        suction_p = np.clip(suction_p, 0, 2e5)
        discharge_p = np.clip(discharge_p, 1e5, 10e5)
        flow_rate = np.clip(flow_rate, 20, 150)
        
        # Temperature (bearing and motor)
        ambient_temp = 30.0  # °C
        if condition == 'normal':
            bearing_temp = ambient_temp + 15 + np.random.normal(0, 2, n_samples)
            motor_temp = ambient_temp + 25 + np.random.normal(0, 3, n_samples)
        elif condition == 'pre_bearing':
            # Increasing bearing temperature
            temp_rise = 20 * np.exp(self.time / (self.duration * 1.5))
            bearing_temp = ambient_temp + 15 + temp_rise + np.random.normal(0, 3, n_samples)
            motor_temp = ambient_temp + 25 + np.random.normal(0, 3, n_samples)
        elif condition == 'pre_seal':
            bearing_temp = ambient_temp + 18 + np.random.normal(0, 2, n_samples)
            motor_temp = ambient_temp + 30 + np.random.normal(0, 4, n_samples)
        elif condition == 'pre_hydraulic':
            bearing_temp = ambient_temp + 20 + np.random.normal(0, 3, n_samples)
            motor_temp = ambient_temp + 35 + np.random.normal(0, 5, n_samples)
        
        bearing_temp = np.clip(bearing_temp, 20, 120)
        motor_temp = np.clip(motor_temp, 20, 100)
        
        # Motor current
        base_current = self.pump_power / (np.sqrt(3) * 380 * 0.85)  # A
        if condition == 'normal':
            current = base_current + np.random.normal(0, 0.5, n_samples)
        elif condition == 'pre_bearing':
            # Slight increase due to friction
            current = base_current * 1.05 + np.random.normal(0, 0.7, n_samples)
        elif condition == 'pre_seal':
            current = base_current * 1.1 + np.random.normal(0, 1.0, n_samples)
        elif condition == 'pre_hydraulic':
            # Higher current due to reduced efficiency
            current = base_current * 1.15 + np.random.normal(0, 1.2, n_samples)
        
        current = np.clip(current, 5, 50)
        
        # Calculate derived features
        tdh = self._calculate_tdh(suction_p, discharge_p, flow_rate)
        efficiency = self._calculate_efficiency(flow_rate, tdh, current)
        npsha = self._calculate_npsh_available(suction_p)
        
        # NPSH required (estimated from pump curve)
        npshr = 3.0 + 0.02 * (flow_rate - self.design_flow)**2
        npsh_margin = npsha - npshr
        
        # Create DataFrame
        df = pd.DataFrame({
            'time': self.time,
            'vibration_raw': vibration,
            'vibration_rms': vibration_rms,
            'vibration_kurtosis': vibration_kurtosis,
            'vibration_skewness': vibration_skewness,
            'suction_pressure_pa': suction_p,
            'discharge_pressure_pa': discharge_p,
            'flow_rate_m3h': flow_rate,
            'bearing_temp_c': bearing_temp,
            'motor_temp_c': motor_temp,
            'motor_current_a': current,
            'tdh_m': tdh,
            'efficiency': efficiency,
            'npsha_m': npsha,
            'npshr_m': npshr,
            'npsh_margin_m': npsh_margin,
            'condition': condition
        })
        
        # Downsample to reduce data size (every 10 samples = 0.01s)
        df = df.iloc[::10].reset_index(drop=True)
        
        logger.info(f"Generated {len(df)} samples for {condition}")
        logger.info(f"Vibration RMS: {vibration_rms.mean():.2f} ± {vibration_rms.std():.2f} mm/s")
        logger.info(f"Efficiency: {efficiency.mean():.3f} ± {efficiency.std():.3f}")
        
        return df
    
    def generate_all_conditions(self,
                                samples_per_condition: Optional[int] = None,
                                save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Menghasilkan dataset untuk semua kondisi.
        
        Parameters:
        -----------
        samples_per_condition : int, optional
            Jumlah sampel per kondisi
        save_path : str, optional
            Path untuk menyimpan CSV
            
        Returns:
        --------
        df_all : pd.DataFrame
            DataFrame gabungan semua kondisi
        """
        conditions = ['normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic']
        
        dfs = []
        for condition in conditions:
            df = self.generate_condition_data(condition, samples_per_condition)
            dfs.append(df)
        
        # Combine all conditions
        df_all = pd.concat(dfs, ignore_index=True)
        
        # Shuffle data
        df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Total samples generated: {len(df_all)}")
        logger.info(f"Class distribution:")
        logger.info(df_all['condition'].value_counts())
        
        # Save to CSV if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df_all.to_csv(save_path, index=False)
            logger.info(f"Data saved to: {save_path}")
        
        return df_all


class HybridDataGenerator(SensorDataGenerator):
    """
    Extended generator yang menggabungkan data sintetis dengan data publik.
    Mendukung pre-training dengan dataset publik (CWRU, Paderborn, NASA, AI4I).
    """
    
    def __init__(self, 
                 sampling_rate: float = 1000.0,
                 duration: float = 3600.0,
                 pump_power: float = 15.0,
                 pump_rpm: float = 2950.0,
                 design_flow: float = 100.0,
                 design_head: float = 50.0,
                 public_data_fraction: float = 0.3):
        """
        Initialize hybrid data generator.
        
        Parameters:
        -----------
        public_data_fraction : float
            Fraksi data publik dalam campuran (0-1)
        """
        super().__init__(sampling_rate, duration, pump_power, pump_rpm, 
                        design_flow, design_head)
        self.public_data_fraction = public_data_fraction
        self.dataset_loader = DatasetLoader()
        
        logger.info(f"HybridDataGenerator initialized with {public_data_fraction*100:.1f}% public data")
    
    def load_and_merge_public_data(self,
                                    dataset_list: List[str] = None,
                                    fraction: float = None) -> pd.DataFrame:
        """
        Load dan gabungkan data dari dataset publik.
        
        Parameters:
        -----------
        dataset_list : list
            List dataset yang digunakan (default dari config)
        fraction : float
            Fraksi data yang diambil (default dari config)
            
        Returns:
        --------
        public_df : pd.DataFrame
            DataFrame data publik yang telah diproses
        """
        if dataset_list is None:
            dataset_list = PRETRAIN_CONFIG['datasets']
        
        if fraction is None:
            fraction = self.public_data_fraction
        
        logger.info(f"Loading public datasets: {dataset_list}")
        
        # Download datasets
        self.dataset_loader.download_all()
        
        # Load unified dataset
        public_df = self.dataset_loader.get_unified_dataset(dataset_list)
        
        if len(public_df) == 0:
            logger.warning("No public data loaded, using synthetic only")
            return pd.DataFrame()
        
        # Sample fraction of data
        if fraction < 1.0:
            public_df = public_df.sample(frac=fraction, random_state=42)
        
        logger.info(f"Loaded {len(public_df)} samples from public datasets")
        
        return public_df
    
    def generate_hybrid_training_data(self,
                                     num_samples: int = 10000,
                                     save_path: str = None) -> pd.DataFrame:
        """
        Generate data training hybrid: campuran sintetis + publik.
        
        Parameters:
        -----------
        num_samples : int
            Total jumlah sampel yang diinginkan
        save_path : str
            Path untuk menyimpan data
            
        Returns:
        --------
        hybrid_df : pd.DataFrame
            DataFrame gabungan sintetis + publik
        """
        logger.info(f"Generating hybrid training data: {num_samples} samples")
        
        # Generate synthetic data
        n_synthetic = int(num_samples * (1 - self.public_data_fraction))
        synthetic_df = self.generate_all_conditions(n_synthetic // 4)
        
        # Load public data
        public_df = self.load_and_merge_public_data()
        
        # If public data available, merge
        if len(public_df) > 0:
            # Normalize public data to match synthetic format
            public_df = self._normalize_public_data(public_df)
            
            # Combine
            hybrid_df = pd.concat([synthetic_df, public_df], ignore_index=True)
            hybrid_df = hybrid_df.sample(frac=1, random_state=42).reset_index(drop=True)
            
            # Limit to num_samples
            if len(hybrid_df) > num_samples:
                hybrid_df = hybrid_df.sample(n=num_samples, random_state=42)
        else:
            hybrid_df = synthetic_df
        
        logger.info(f"Hybrid dataset created: {len(hybrid_df)} samples")
        logger.info(f"  - Synthetic: {len(synthetic_df)}")
        logger.info(f"  - Public: {len(public_df) if len(public_df) > 0 else 0}")
        
        # Save if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            hybrid_df.to_csv(save_path, index=False)
            logger.info(f"Hybrid data saved to: {save_path}")
        
        return hybrid_df
    
    def _normalize_public_data(self, public_df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalisasi data publik ke format standar.
        
        Parameters:
        -----------
        public_df : pd.DataFrame
            DataFrame data publik
            
        Returns:
        --------
        normalized_df : pd.DataFrame
            DataFrame dengan format standar
        """
        # Map common columns to standard names
        column_mapping = {
            # CWRU mappings
            'vibration': 'vibration_rms',
            'rpm': 'pump_rpm',
            
            # NASA C-MAPSS mappings
            'sensor2': 'vibration_rms',  # Typical vibration sensor
            'sensor3': 'bearing_temp_c',  # Typical temperature sensor
            
            # AI4I mappings
            'torque': 'motor_torque',
            'air_temp_k': 'motor_temp_c',  # Converted from Kelvin
        }
        
        # Rename columns if they exist
        for old_col, new_col in column_mapping.items():
            if old_col in public_df.columns and new_col not in public_df.columns:
                public_df = public_df.rename(columns={old_col: new_col})
        
        # Add missing columns with default values
        required_cols = [
            'vibration_rms', 'vibration_kurtosis', 'tdh_m', 
            'efficiency', 'npsh_margin_m', 'bearing_temp_c', 'condition'
        ]
        
        for col in required_cols:
            if col not in public_df.columns:
                if col == 'condition':
                    # Infer condition from other columns
                    if 'fault_type' in public_df.columns:
                        public_df[col] = public_df['fault_type']
                    elif 'machine_failure' in public_df.columns:
                        public_df[col] = public_df['machine_failure'].map({0: 'normal', 1: 'pre_bearing'})
                    else:
                        public_df[col] = 'normal'
                elif col == 'vibration_kurtosis':
                    public_df[col] = 3.0  # Normal kurtosis
                elif col == 'tdh_m':
                    public_df[col] = self.design_head
                elif col == 'efficiency':
                    public_df[col] = 0.82
                elif col == 'npsh_margin_m':
                    public_df[col] = 5.0
                elif col == 'bearing_temp_c':
                    public_df[col] = 45.0
                else:
                    public_df[col] = 0.0
        
        # Ensure condition values are valid
        valid_conditions = ['normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic']
        public_df['condition'] = public_df['condition'].apply(
            lambda x: x if x in valid_conditions else 'normal'
        )
        
        # Select only required columns
        available_cols = [col for col in required_cols if col in public_df.columns]
        normalized_df = public_df[available_cols].copy()
        
        return normalized_df


def generate_sensor_data(condition: str = 'normal',
                        duration: float = 600.0,
                        sampling_rate: float = 1000.0) -> pd.DataFrame:
    """
    Fungsi helper untuk generate data sensor.
    
    Parameters:
    -----------
    condition : str
        Kondisi pompa
    duration : float
        Durasi dalam detik
    sampling_rate : float
        Frekuensi sampling
        
    Returns:
    --------
    df : pd.DataFrame
        DataFrame dengan data sensor
    """
    generator = SensorDataGenerator(
        sampling_rate=sampling_rate,
        duration=duration
    )
    
    return generator.generate_condition_data(condition)


def generate_all_sensor_data(output_file: str = "output/sensor_data.csv",
                             duration_per_condition: float = 3600.0) -> pd.DataFrame:
    """
    Fungsi utama untuk generate data sensor semua kondisi.
    
    Parameters:
    -----------
    output_file : str
        Path file output CSV
    duration_per_condition : float
        Durasi per kondisi dalam detik
        
    Returns:
    --------
    df : pd.DataFrame
        DataFrame gabungan semua kondisi
    """
    logger.info("=" * 60)
    logger.info("SENSOR DATA GENERATION")
    logger.info("=" * 60)
    
    generator = SensorDataGenerator(
        sampling_rate=1000.0,  # 1 kHz
        duration=duration_per_condition
    )
    
    df = generator.generate_all_conditions(save_path=output_file)
    
    logger.info("\\nFeature statistics:")
    feature_cols = ['vibration_rms', 'vibration_kurtosis', 'tdh_m', 
                   'efficiency', 'npsh_margin_m', 'bearing_temp_c']
    logger.info(df[feature_cols].describe())
    
    logger.info("=" * 60)
    
    return df


def generate_hybrid_data(output_file: str = "output/hybrid_data.csv",
                         num_samples: int = 10000) -> pd.DataFrame:
    """
    Generate hybrid data (synthetic + public).
    
    Parameters:
    -----------
    output_file : str
        Path output file
    num_samples : int
        Total number of samples
        
    Returns:
    --------
    df : pd.DataFrame
        Hybrid dataset
    """
    logger.info("=" * 60)
    logger.info("HYBRID DATA GENERATION")
    logger.info("=" * 60)
    
    generator = HybridDataGenerator(
        public_data_fraction=PRETRAIN_CONFIG['public_data_fraction']
    )
    
    df = generator.generate_hybrid_training_data(
        num_samples=num_samples,
        save_path=output_file
    )
    
    logger.info("=" * 60)
    
    return df


if __name__ == "__main__":
    # Test data generation
    logging.basicConfig(level=logging.INFO)
    
    # Test standard generator
    df = generate_all_sensor_data()
    print(f"\\nStandard data generation completed!")
    print(f"Total samples: {len(df)}")
    print(f"Features: {list(df.columns)}")
    
    # Test hybrid generator
    df_hybrid = generate_hybrid_data(num_samples=5000)
    print(f"\\nHybrid data generation completed!")
    print(f"Total samples: {len(df_hybrid)}")
