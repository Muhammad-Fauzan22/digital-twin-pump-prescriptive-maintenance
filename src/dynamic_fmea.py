"""
dynamic_fmea.py
===============
Modul untuk perhitungan Dynamic FMEA (Failure Mode and Effects Analysis).
Mendukung: Perhitungan RPN dinamis berdasarkan probabilitas model ML,
getaran real-time, dan severity/occurrence/detection yang adaptif.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

try:
    from .config import FMEA_CONFIG, PUMP_CONFIG
except ImportError:
    from src.config import FMEA_CONFIG, PUMP_CONFIG


logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Enum untuk tingkat risiko berdasarkan RPN."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class FMEAResult:
    """Data class untuk hasil perhitungan FMEA."""
    failure_mode: str
    severity: int
    occurrence: float
    detection: int
    rpn: float
    risk_level: str
    recommendation: str
    probability_ml: float
    vibration_rms: float


class DynamicFMEA:
    """
    Kelas untuk perhitungan Dynamic FMEA pada pompa sentrifugal.
    Mengintegrasikan output model ML dengan perhitungan risiko tradisional.
    """
    
    def __init__(self, config: Dict = None):
        """
        Inisialisasi Dynamic FMEA.
        
        Parameters:
        -----------
        config : dict
            Konfigurasi FMEA (default dari FMEA_CONFIG)
        """
        if config is None:
            config = FMEA_CONFIG
        
        self.config = config
        self.alpha = config['alpha']
        self.beta = config['beta']
        self.vibration_threshold = config['vibration_threshold']
        
        # Severity, Occurrence, Detection matrices
        self.severity_matrix = config['severity_matrix']
        self.occurrence_base = config['occurrence_base']
        self.detection_matrix = config['detection_matrix']
        self.risk_thresholds = config['risk_thresholds']
        
        logger.info("DynamicFMEA initialized")
        logger.info(f"Alpha (prob weight): {self.alpha}, Beta (vib weight): {self.beta}")
    
    def compute_dynamic_occurrence(self,
                                    base_occurrence: int,
                                    prob_fail: float,
                                    vibration_rms: float) -> float:
        """
        Hitung occurrence dinamis berdasarkan probabilitas ML dan getaran.
        
        Formula: O_dyn = min(10, O_base + α·P_fail + β·(V_rms/V_th))
        
        Parameters:
        -----------
        base_occurrence : int
            Nilai occurrence dasar (1-10)
        prob_fail : float
            Probabilitas failure dari model ML (0-1)
        vibration_rms : float
            Nilai RMS getaran (mm/s)
            
        Returns:
        --------
        occurrence : float
            Nilai occurrence dinamis (1-10)
        """
        # Normalize vibration relative to threshold
        vib_ratio = vibration_rms / self.vibration_threshold
        
        # Calculate dynamic occurrence
        occurrence = base_occurrence + self.alpha * prob_fail + self.beta * vib_ratio
        
        # Clamp to valid range
        occurrence = min(10.0, max(1.0, occurrence))
        
        return occurrence
    
    def compute_rpn(self,
                   severity: int,
                   occurrence: float,
                   detection: int) -> float:
        """
        Hitung Risk Priority Number (RPN).
        
        Formula: RPN = S × O × D
        
        Parameters:
        -----------
        severity : int
            Severity rating (1-10)
        occurrence : float
            Occurrence rating (1-10)
        detection : int
            Detection rating (1-10)
            
        Returns:
        --------
        rpn : float
            Risk Priority Number
        """
        rpn = severity * occurrence * detection
        return rpn
    
    def determine_risk_level(self, rpn: float) -> str:
        """
        Tentukan tingkat risiko berdasarkan RPN.
        
        Parameters:
        -----------
        rpn : float
            Risk Priority Number
            
        Returns:
        --------
        risk_level : str
            'low', 'medium', 'high', atau 'critical'
        """
        if rpn < self.risk_thresholds['low']:
            return RiskLevel.LOW.value
        elif rpn < self.risk_thresholds['medium']:
            return RiskLevel.MEDIUM.value
        elif rpn < self.risk_thresholds['high']:
            return RiskLevel.HIGH.value
        else:
            return RiskLevel.CRITICAL.value
    
    def get_recommendation(self,
                          failure_mode: str,
                          risk_level: str,
                          rpn: float) -> str:
        """
        Dapatkan rekomendasi tindakan berdasarkan mode dan risiko.
        
        Parameters:
        -----------
        failure_mode : str
            Mode kegagalan (normal, pre_bearing, pre_seal, pre_hydraulic)
        risk_level : str
            Tingkat risiko
        rpn : float
            Nilai RPN
            
        Returns:
        --------
        recommendation : str
            Rekomendasi tindakan preskriptif
        """
        recommendations = {
            'normal': {
                'low': "Operasi normal. Lanjutkan pemantauan rutin.",
                'medium': "Operasi normal. Perhatikan tren parameter.",
                'high': "Anomali terdeteksi. Lakukan inspeksi visual.",
            },
            'pre_bearing': {
                'low': "Early warning bearing. Tingkatkan frekuensi pemantauan getaran.",
                'medium': "Degradasi bearing terdeteksi. Perencanaan penggantian bearing dalam 1-2 bulan.",
                'high': "Kerusakan bearing signifikan. Penggantian bearing direkomendasikan dalam 2 minggu.",
                'critical': "Kegagalan bearing imminent. STOP operasi, ganti bearing segera!",
            },
            'pre_seal': {
                'low': "Early warning seal. Monitor kebocoran dan suhu.",
                'medium': "Degradasi seal terdeteksi. Perencanaan maintenance seal.",
                'high': "Kebocoran seal signifikan. Ganti seal dalam 1 minggu.",
                'critical': "Kebocoran seal parah. STOP operasi, ganti seal segera!",
            },
            'pre_hydraulic': {
                'low': "Early warning kavitasi. Monitor NPSH margin.",
                'medium': "Kavitasi ringan terdeteksi. Periksa sistem hisap, naikkan tekanan hisap jika memungkinkan.",
                'high': "Kavitasi signifikan. Kurangi beban pompa, periksa sistem hisap.",
                'critical': "Kavitasi parah! STOP operasi, periksa sistem hisap dan impeller!",
            },
        }
        
        # Get recommendation for failure mode and risk level
        mode_recs = recommendations.get(failure_mode, recommendations['normal'])
        rec = mode_recs.get(risk_level, "Lakukan inspeksi menyeluruh.")
        
        # Add RPN information
        rec += f" (RPN: {rpn:.1f})"
        
        return rec
    
    def analyze_condition(self,
                        condition: str,
                        prob_fail: float,
                        vibration_rms: float) -> FMEAResult:
        """
        Analisis kondisi pompa dan hitung FMEA dinamis.
        
        Parameters:
        -----------
        condition : str
            Kondisi pompa (normal, pre_bearing, pre_seal, pre_hydraulic)
        prob_fail : float
            Probabilitas failure dari model ML
        vibration_rms : float
            Nilai RMS getaran
            
        Returns:
        --------
        result : FMEAResult
            Hasil perhitungan FMEA lengkap
        """
        # Get base ratings
        severity = self.severity_matrix.get(condition, 1)
        occurrence_base = self.occurrence_base.get(condition, 1)
        detection = self.detection_matrix.get(condition, 1)
        
        # Calculate dynamic occurrence
        occurrence = self.compute_dynamic_occurrence(
            occurrence_base, prob_fail, vibration_rms
        )
        
        # Calculate RPN
        rpn = self.compute_rpn(severity, occurrence, detection)
        
        # Determine risk level
        risk_level = self.determine_risk_level(rpn)
        
        # Get recommendation
        recommendation = self.get_recommendation(condition, risk_level, rpn)
        
        # Create result
        result = FMEAResult(
            failure_mode=condition,
            severity=severity,
            occurrence=occurrence,
            detection=detection,
            rpn=rpn,
            risk_level=risk_level,
            recommendation=recommendation,
            probability_ml=prob_fail,
            vibration_rms=vibration_rms
        )
        
        return result
    
    def analyze_all_conditions(self,
                              conditions: List[str],
                              probabilities: np.ndarray,
                              vibration_rms: float) -> List[FMEAResult]:
        """
        Analisis semua kondisi dengan probabilitas dari model ML.
        
        Parameters:
        -----------
        conditions : list
            List nama kondisi
        probabilities : np.ndarray
            Probabilitas untuk setiap kondisi (softmax output)
        vibration_rms : float
            Nilai RMS getaran
            
        Returns:
        --------
        results : list of FMEAResult
            List hasil FMEA untuk setiap kondisi
        """
        results = []
        
        for i, condition in enumerate(conditions):
            prob = probabilities[i]
            
            # Only analyze if probability is significant
            if prob > 0.01:  # 1% threshold
                result = self.analyze_condition(condition, prob, vibration_rms)
                results.append(result)
        
        # Sort by RPN (descending)
        results.sort(key=lambda x: x.rpn, reverse=True)
        
        return results
    
    def get_priority_action(self, results: List[FMEAResult]) -> str:
        """
        Dapatkan tindakan prioritas tertinggi dari semua hasil FMEA.
        
        Parameters:
        -----------
        results : list of FMEAResult
            List hasil FMEA (sudah di-sort by RPN)
            
        Returns:
        --------
        action : str
            Rekomendasi tindakan prioritas tertinggi
        """
        if not results:
            return "Tidak ada data untuk analisis."
        
        # Highest priority is first (highest RPN)
        top_result = results[0]
        
        action = (
            f"PRIORITAS: {top_result.failure_mode.upper()}\\n"
            f"RPN: {top_result.rpn:.1f} ({top_result.risk_level.upper()})\\n"
            f"Rekomendasi: {top_result.recommendation}"
        )
        
        return action
    
    def generate_fmea_report(self,
                            results: List[FMEAResult],
                            timestamp: str = None) -> str:
        """
        Generate laporan FMEA dalam format teks.
        
        Parameters:
        -----------
        results : list of FMEAResult
            List hasil FMEA
        timestamp : str
            Timestamp untuk laporan
            
        Returns:
        --------
        report : str
            Laporan FMEA format teks
        """
        if timestamp is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""
{'='*80}
DYNAMIC FMEA REPORT - POMPA SENTRIFUGAL {PUMP_CONFIG['name']}
{'='*80}
Timestamp: {timestamp}
Pump: {PUMP_CONFIG['type']} @ {PUMP_CONFIG['location']}

HASIL ANALISIS RISIKO:
{'-'*80}
"""
        
        for i, result in enumerate(results, 1):
            report += f"""
{i}. Failure Mode: {result.failure_mode.upper()}
   Severity (S): {result.severity}
   Occurrence (O): {result.occurrence:.2f}
   Detection (D): {result.detection}
   RPN: {result.rpn:.2f} [{result.risk_level.upper()}]
   ML Probability: {result.probability_ml:.3f}
   Vibration RMS: {result.vibration_rms:.2f} mm/s
   
   Rekomendasi: {result.recommendation}
{'-'*80}
"""
        
        # Priority action
        priority = self.get_priority_action(results)
        report += f"""
PRIORITAS TINDAKAN:
{priority}
{'='*80}
"""
        
        return report
    
    def save_report(self,
                   results: List[FMEAResult],
                   filepath: str):
        """
        Simpan laporan FMEA ke file.
        
        Parameters:
        -----------
        results : list of FMEAResult
            List hasil FMEA
        filepath : str
            Path file output
        """
        report = self.generate_fmea_report(results)
        
        with open(filepath, 'w') as f:
            f.write(report)
        
        logger.info(f"FMEA report saved to: {filepath}")


def compute_dynamic_rpn(prob_fail: float,
                        vibration_rms: float,
                        vibration_threshold: float = 7.1,
                        O_base: int = 4,
                        S: int = 8,
                        D: int = 3,
                        alpha: float = 3,
                        beta: float = 2) -> Tuple[float, str, str]:
    """
    Fungsi helper untuk menghitung RPN dinamis.
    
    Parameters:
    -----------
    prob_fail : float
        Probabilitas failure dari model ML
    vibration_rms : float
        Nilai RMS getaran
    vibration_threshold : float
        Threshold getaran (ISO 10816)
    O_base : int
        Occurrence dasar
    S : int
        Severity
    D : int
        Detection
    alpha : float
        Bobot probabilitas
    beta : float
        Bobot vibrasi
        
    Returns:
    --------
    rpn : float
        Risk Priority Number
    risk_level : str
        Tingkat risiko
    recommendation : str
        Rekomendasi tindakan
    """
    fmea = DynamicFMEA()
    
    # Calculate dynamic occurrence
    O_dyn = min(10, O_base + alpha * prob_fail + beta * (vibration_rms / vibration_threshold))
    
    # Calculate RPN
    rpn = S * O_dyn * D
    
    # Determine risk level
    if rpn < 100:
        risk_level = "LOW"
        recommendation = "Pemantauan rutin. Tidak ada tindakan segera."
    elif rpn < 200:
        risk_level = "MEDIUM"
        recommendation = "Perencanaan maintenance. Tingkatkan pemantauan."
    elif rpn < 400:
        risk_level = "HIGH"
        recommendation = "Tindakan segera diperlukan. Jadwalkan maintenance."
    else:
        risk_level = "CRITICAL"
        recommendation = "STOP operasi! Maintenance emergency diperlukan."
    
    return rpn, risk_level, recommendation


def main_fmea_analysis(condition: str = 'pre_bearing',
                       prob_fail: float = 0.75,
                       vibration_rms: float = 8.5) -> FMEAResult:
    """
    Fungsi utama untuk analisis FMEA.
    
    Parameters:
    -----------
    condition : str
        Kondisi pompa
    prob_fail : float
        Probabilitas failure
    vibration_rms : float
        Nilai RMS getaran
        
    Returns:
    --------
    result : FMEAResult
        Hasil analisis FMEA
    """
    logger.info("=" * 60)
    logger.info("DYNAMIC FMEA ANALYSIS")
    logger.info("=" * 60)
    
    fmea = DynamicFMEA()
    result = fmea.analyze_condition(condition, prob_fail, vibration_rms)
    
    logger.info(f"Failure Mode: {result.failure_mode}")
    logger.info(f"Severity: {result.severity}")
    logger.info(f"Occurrence: {result.occurrence:.2f}")
    logger.info(f"Detection: {result.detection}")
    logger.info(f"RPN: {result.rpn:.2f}")
    logger.info(f"Risk Level: {result.risk_level.upper()}")
    logger.info(f"Recommendation: {result.recommendation}")
    
    logger.info("=" * 60)
    
    return result


if __name__ == "__main__":
    # Test FMEA analysis
    logging.basicConfig(level=logging.INFO)
    
    # Test different conditions
    test_cases = [
        ('normal', 0.95, 2.1),
        ('pre_bearing', 0.75, 8.5),
        ('pre_seal', 0.60, 5.2),
        ('pre_hydraulic', 0.80, 7.8),
    ]
    
    fmea = DynamicFMEA()
    
    for condition, prob, vib in test_cases:
        print(f"\\n{'='*60}")
        result = fmea.analyze_condition(condition, prob, vib)
        print(f"Condition: {condition}")
        print(f"RPN: {result.rpn:.2f} ({result.risk_level})")
        print(f"Recommendation: {result.recommendation}")
