"""
extended_data_generator.py
==========================
Extended data generator untuk 8+ failure modes:
1. Normal
2. Pre-Bearing (ball bearing degradation)
3. Pre-Seal (mechanical seal wear)
4. Pre-Hydraulic (cavitation)
5. Misalignment (shaft misalignment)
6. Unbalance (rotor unbalance)
7. Looseness (component looseness)
8. Gear Fault (gearbox/gear mesh fault)
9. Crack (structural crack in impeller/casing)

Includes realistic physics-based signal generation.
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis, skew
from typing import Dict, List, Tuple, Optional
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ExtendedDataGenerator:
    """
    Generator data sensor sintetis untuk 9 kondisi pompa.
    Setiap kondisi memiliki karakteristik getaran unik berdasarkan fisika kegagalan.
    """
    
    def __init__(self,
                 sampling_rate: float = 10000.0,  # Hz - higher for gear analysis
                 duration: float = 60.0,          # seconds
                 pump_rpm: float = 2950.0,
                 base_frequency: float = 2950/60):  # shaft frequency
        """
        Inisialisasi generator dengan parameter pompa.
        
        Parameters:
        -----------
        sampling_rate : float
            Frekuensi sampling (Hz)
        duration : float
            Durasi data (detik)
        pump_rpm : float
            Kecepatan putar (RPM)
        base_frequency : float
            Frekuensi poros (Hz)
        """
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.pump_rpm = pump_rpm
        self.base_freq = pump_rpm / 60.0  # shaft frequency in Hz
        
        # Calculate gear mesh frequency (assuming 1:1 gearbox for auxiliary)
        self.gear_mesh_freq = self.base_freq * 20  # 20 teeth gear
        
        # Time array
        self.time = np.arange(0, duration, 1/sampling_rate)
        self.n_samples = len(self.time)
        
        # Condition parameters dictionary
        self.condition_params = self._init_condition_params()
        
        logger.info(f"[ExtendedGen] Initialized: {self.n_samples} samples @ {sampling_rate} Hz")
        logger.info(f"[ExtendedGen] Base frequency: {self.base_freq:.2f} Hz")
        logger.info(f"[ExtendedGen] Gear mesh freq: {self.gear_mesh_freq:.2f} Hz")
    
    def _init_condition_params(self) -> Dict:
        """Initialize parameter untuk setiap kondisi."""
        
        params = {
            'normal': {
                'description': 'Healthy pump, normal operation',
                'vibration_rms_range': (1.5, 3.0),
                'dominant_freqs': [self.base_freq, self.base_freq * 6],  # 1x, 6x shaft
                'peak_to_peak_factor': 2.0,
                'kurtosis_range': (3.0, 5.0),
                'skewness_range': (-0.5, 0.5),
                'temperature_rise': 15,  # °C above ambient
                'efficiency_range': (75, 85),
            },
            'pre_bearing': {
                'description': 'Bearing degradation (ball/roller wear)',
                'vibration_rms_range': (4.0, 8.0),
                'dominant_freqs': [
                    self.base_freq * 3.585,  # BPFO (outer race)
                    self.base_freq * 5.415,  # BPFI (inner race)
                    self.base_freq * 2.357,  # BSF (ball spin)
                ],
                'peak_to_peak_factor': 4.0,
                'kurtosis_range': (5.0, 15.0),  # High kurtosis for impacts
                'skewness_range': (-1.0, 1.0),
                'temperature_rise': 25,
                'efficiency_range': (65, 75),
            },
            'pre_seal': {
                'description': 'Mechanical seal wear/leakage',
                'vibration_rms_range': (3.5, 6.0),
                'dominant_freqs': [
                    self.base_freq * 2,  # 2x shaft
                    self.base_freq * 0.5,  # Low frequency from leakage
                ],
                'peak_to_peak_factor': 3.0,
                'kurtosis_range': (3.5, 6.0),
                'skewness_range': (-0.8, 0.8),
                'temperature_rise': 20,
                'efficiency_range': (60, 70),
            },
            'pre_hydraulic': {
                'description': 'Cavitation/hydraulic instability',
                'vibration_rms_range': (5.0, 10.0),
                'dominant_freqs': [
                    self.base_freq * 6,  # Blade pass
                    self.base_freq * 12,  # 2x blade pass
                    1000,  # High freq broadband (cavitation bubbles)
                    3000,  # Very high freq
                ],
                'peak_to_peak_factor': 5.0,
                'kurtosis_range': (4.0, 8.0),
                'skewness_range': (0.5, 2.0),  # Positive skew from impulses
                'temperature_rise': 30,
                'efficiency_range': (55, 70),
            },
            'misalignment': {
                'description': 'Shaft misalignment (coupling/ bearings)',
                'vibration_rms_range': (4.5, 9.0),
                'dominant_freqs': [
                    self.base_freq * 1,  # 1x shaft
                    self.base_freq * 2,  # 2x shaft (angular misalignment)
                    self.base_freq * 3,  # 3x shaft (parallel misalignment)
                ],
                'peak_to_peak_factor': 3.5,
                'kurtosis_range': (3.0, 5.0),
                'skewness_range': (-0.3, 0.3),
                'temperature_rise': 22,
                'efficiency_range': (68, 78),
            },
            'unbalance': {
                'description': 'Rotor unbalance (impeller/shaft)',
                'vibration_rms_range': (4.0, 8.5),
                'dominant_freqs': [
                    self.base_freq * 1,  # 1x shaft (dominant)
                ],
                'peak_to_peak_factor': 3.0,
                'kurtosis_range': (3.0, 4.5),
                'skewness_range': (-0.2, 0.2),
                'temperature_rise': 18,
                'efficiency_range': (70, 80),
            },
            'looseness': {
                'description': 'Component looseness (mounting/frame)',
                'vibration_rms_range': (5.0, 12.0),
                'dominant_freqs': [
                    self.base_freq * 0.5,  # Sub-synchronous
                    self.base_freq * 2,    # 2x shaft
                    self.base_freq * 3,    # 3x shaft
                ],
                'peak_to_peak_factor': 6.0,
                'kurtosis_range': (4.0, 10.0),
                'skewness_range': (-1.0, 1.0),
                'temperature_rise': 20,
                'efficiency_range': (65, 75),
            },
            'gear_fault': {
                'description': 'Gear mesh fault (if gearbox present)',
                'vibration_rms_range': (5.0, 12.0),
                'dominant_freqs': [
                    self.gear_mesh_freq,          # GMF (gear mesh)
                    self.gear_mesh_freq - self.base_freq,  # Sideband
                    self.gear_mesh_freq + self.base_freq,  # Sideband
                ],
                'peak_to_peak_factor': 5.0,
                'kurtosis_range': (5.0, 12.0),
                'skewness_range': (-0.5, 0.5),
                'temperature_rise': 28,
                'efficiency_range': (60, 72),
            },
            'crack': {
                'description': 'Structural crack (impeller/casing)',
                'vibration_rms_range': (4.5, 9.0),
                'dominant_freqs': [
                    self.base_freq * 1,  # 1x shaft
                    self.base_freq * 2,  # 2x (crack breathing)
                    self.base_freq * 3,  # 3x (higher harmonics)
                ],
                'peak_to_peak_factor': 4.0,
                'kurtosis_range': (4.5, 8.0),
                'skewness_range': (-1.0, 0.5),  # Asymmetric
                'temperature_rise': 35,  # More heating
                'efficiency_range': (55, 68),
            }
        }
        
        return params
    
    def _generate_base_signal(self, 
                              condition: str,
                              add_noise: bool = True) -> np.ndarray:
        """
        Generate base vibration signal untuk kondisi tertentu.
        
        Parameters:
        -----------
        condition : str
            Nama kondisi
        add_noise : bool
            Tambahkan noise
            
        Returns:
        --------
        signal : np.ndarray
            Sinyal getaran
        """
        params = self.condition_params[condition]
        
        # Initialize signal
        signal = np.zeros(self.n_samples)
        
        # Add components at dominant frequencies
        for freq in params['dominant_freqs']:
            # Random amplitude based on condition
            amplitude = np.random.uniform(0.1, 0.5) * np.random.choice([1, -1])
            phase = np.random.uniform(0, 2*np.pi)
            
            component = amplitude * np.sin(2 * np.pi * freq * self.time + phase)
            signal += component
        
        # Add random noise if requested
        if add_noise:
            noise = np.random.normal(0, 0.1, self.n_samples)
            signal += noise
        
        # Scale to target RMS
        target_rms = np.random.uniform(*params['vibration_rms_range'])
        current_rms = np.sqrt(np.mean(signal**2))
        
        if current_rms > 0:
            signal = signal * (target_rms / current_rms)
        
        # Add impulse components for certain conditions
        if condition in ['pre_bearing', 'looseness', 'gear_fault']:
            # Random impulses
            n_impulses = np.random.randint(10, 100)
            impulse_times = np.random.randint(0, self.n_samples, n_impulses)
            impulse_amplitude = np.random.uniform(0.5, 2.0, n_impulses)
            
            for t, amp in zip(impulse_times, impulse_amplitude):
                width = int(0.001 * self.sampling_rate)  # 1ms
                if t + width < self.n_samples:
                    impulse_shape = np.exp(-np.linspace(0, 5, width))
                    signal[t:t+width] += amp * impulse_shape
        
        # Add high frequency for cavitation
        if condition == 'pre_hydraulic':
            hf_component = np.random.uniform(0.3, 0.8) * np.random.randn(self.n_samples)
            # Bandpass filter
            b, a = signal.butter(4, [0.1, 0.4], 'band')
            hf_filtered = signal.filtfilt(b, a, hf_component)
            signal += hf_filtered
        
        return signal
    
    def _calculate_features(self, signal: np.ndarray) -> Dict:
        """
        Hitung fitur-fitur dari sinyal getaran.
        
        Parameters:
        -----------
        signal : np.ndarray
            Sinyal getaran
            
        Returns:
        --------
        features : dict
            Dictionary fitur
        """
        # Time domain features
        rms = np.sqrt(np.mean(signal**2))
        peak = np.max(np.abs(signal))
        peak_to_peak = np.max(signal) - np.min(signal)
        kurt = kurtosis(signal, fisher=True)
        skewness = skew(signal)
        
        # Crest factor
        crest_factor = peak / rms if rms > 0 else 0
        
        # Frequency domain features
        fft = np.fft.fft(signal)
        freq = np.fft.fftfreq(len(signal), 1/self.sampling_rate)
        
        # Power spectral density
        psd = np.abs(fft)**2
        
        # Find dominant frequencies
        positive_freq_idx = freq > 0
        freq_pos = freq[positive_freq_idx]
        psd_pos = psd[positive_freq_idx]
        
        # Find peaks
        peak_indices = signal.find_peaks(psd_pos, height=np.max(psd_pos)*0.1)[0]
        dominant_freqs = freq_pos[peak_indices][:5] if len(peak_indices) > 0 else []
        
        return {
            'vibration_rms': rms,
            'vibration_peak': peak,
            'vibration_peak_to_peak': peak_to_peak,
            'vibration_kurtosis': kurt,
            'vibration_skewness': skewness,
            'crest_factor': crest_factor,
            'dominant_frequencies': dominant_freqs.tolist() if len(dominant_freqs) > 0 else []
        }
    
    def generate_condition_data(self, 
                                condition: str,
                                n_samples: int = 100) -> pd.DataFrame:
        """
        Generate data untuk satu kondisi.
        
        Parameters:
        -----------
        condition : str
            Nama kondisi
        n_samples : int
            Jumlah sampel time series
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame dengan data time series
        """
        if condition not in self.condition_params:
            raise ValueError(f"Unknown condition: {condition}")
        
        logger.info(f"[ExtendedGen] Generating data for condition: {condition}")
        
        params = self.condition_params[condition]
        
        # Generate multiple segments
        all_data = []
        
        for seg in range(n_samples):
            # Generate vibration signal
            vibration = self._generate_base_signal(condition)
            
            # Calculate features
            features = self._calculate_features(vibration)
            
            # Add other sensor readings
            # Temperature (with some variation)
            temperature = 30 + params['temperature_rise'] + np.random.normal(0, 2)
            
            # Efficiency
            efficiency = np.random.uniform(*params['efficiency_range'])
            
            # Pressure
            suction_pressure = 0.5 + np.random.normal(0, 0.05)
            discharge_pressure = 5.0 + np.random.normal(0, 0.2)
            
            # Flow rate
            flow_rate = 100 + np.random.normal(0, 5)
            
            # Current
            current = 25 + (85 - efficiency) / 85 * 10 + np.random.normal(0, 1)
            
            # NPSH margin
            npsh_margin = np.random.uniform(2, 6)
            
            # RUL (remaining useful life) - simulated
            if condition == 'normal':
                rul = np.random.randint(100, 150)
            elif 'pre' in condition:
                rul = np.random.randint(20, 80)
            else:
                rul = np.random.randint(10, 50)
            
            record = {
                'time': seg,
                'vibration_rms': features['vibration_rms'],
                'vibration_peak': features['vibration_peak'],
                'vibration_kurtosis': features['vibration_kurtosis'],
                'vibration_skewness': features['vibration_skewness'],
                'crest_factor': features['crest_factor'],
                'temperature_c': temperature,
                'efficiency': efficiency,
                'suction_pressure_bar': suction_pressure,
                'discharge_pressure_bar': discharge_pressure,
                'flow_rate_m3h': flow_rate,
                'current_a': current,
                'npsh_margin_m': npsh_margin,
                'rul_cycles': rul,
                'condition': condition
            }
            
            # Add dominant frequencies as separate columns
            for i, freq in enumerate(features['dominant_frequencies'][:5]):
                record[f'dominant_freq_{i+1}'] = freq
            
            all_data.append(record)
        
        df = pd.DataFrame(all_data)
        
        logger.info(f"[ExtendedGen] Generated {len(df)} samples for {condition}")
        
        return df
    
    def generate_all_conditions(self,
                               samples_per_condition: int = 100,
                               save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Generate data untuk semua kondisi.
        
        Parameters:
        -----------
        samples_per_condition : int
            Sampel per kondisi
        save_path : str, optional
            Path untuk menyimpan CSV
            
        Returns:
        --------
        df : pd.DataFrame
            DataFrame gabungan
        """
        logger.info("=" * 60)
        logger.info("GENERATING EXTENDED DATASET")
        logger.info("=" * 60)
        
        conditions = list(self.condition_params.keys())
        
        dfs = []
        for condition in conditions:
            df = self.generate_condition_data(condition, samples_per_condition)
            dfs.append(df)
        
        # Combine
        df_all = pd.concat(dfs, ignore_index=True)
        
        # Shuffle
        df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Add label encoding
        label_map = {cond: i for i, cond in enumerate(conditions)}
        df_all['label'] = df_all['condition'].map(label_map)
        
        logger.info(f"\n[ExtendedGen] Total samples: {len(df_all)}")
        logger.info("[ExtendedGen] Class distribution:")
        logger.info(df_all['condition'].value_counts())
        
        if save_path:
            df_all.to_csv(save_path, index=False)
            logger.info(f"[ExtendedGen] Data saved to: {save_path}")
        
        return df_all
    
    def get_feature_columns(self) -> List[str]:
        """
        Get list of feature columns.
        
        Returns:
        --------
        columns : list
            List column names
        """
        return [
            'vibration_rms',
            'vibration_peak',
            'vibration_kurtosis',
            'vibration_skewness',
            'crest_factor',
            'temperature_c',
            'efficiency',
            'suction_pressure_bar',
            'discharge_pressure_bar',
            'flow_rate_m3h',
            'current_a',
            'npsh_margin_m',
        ]
    
    def get_condition_info(self, condition: str) -> Dict:
        """Get information about a condition."""
        return self.condition_params.get(condition, {})


def generate_extended_dataset(output_file: str = "output/extended_sensor_data.csv",
                             samples_per_condition: int = 200) -> pd.DataFrame:
    """
    Fungsi utama untuk generate extended dataset.
    
    Parameters:
    -----------
    output_file : str
        Path file output
    samples_per_condition : int
        Sampel per kondisi
        
    Returns:
    --------
    df : pd.DataFrame
        Dataset
    """
    generator = ExtendedDataGenerator(
        sampling_rate=10000,
        duration=60,
        pump_rpm=2950
    )
    
    df = generator.generate_all_conditions(
        samples_per_condition=samples_per_condition,
        save_path=output_file
    )
    
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Generate dataset
    df = generate_extended_dataset()
    
    print(f"\nDataset generated: {len(df)} samples")
    print(f"Conditions: {df['condition'].unique()}")
    print(f"\nFeature columns: {df.columns.tolist()}")
