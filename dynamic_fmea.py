"""
dynamic_fmea.py
===============
Modul untuk perhitungan Dynamic FMEA (Failure Mode and Effects Analysis).
RPN (Risk Priority Number) dihitung secara dinamis berdasarkan:
- Probabilitas failure dari model LSTM
- Nilai getaran aktual
- Parameter FMEA base (Severity, Occurrence, Detection)

Output: RPN dinamis dan rekomendasi tindakan
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json


class RiskLevel(Enum):
    """Enum untuk tingkat risiko berdasarkan RPN."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


@dataclass
class FMEAParameters:
    """Data class untuk parameter FMEA."""
    severity: int          # S: 1-10 (impact of failure)
    occurrence_base: int   # O_base: 1-10 (base likelihood)
    detection: int         # D: 1-10 (ability to detect)
    alpha: float          # Weight for probability from ML model
    beta: float           # Weight for vibration ratio


class FailureMode:
    """
    Kelas untuk mendefinisikan mode kegagalan.
    """
    
    def __init__(self,
                 name: str,
                 description: str,
                 fmea_params: FMEAParameters,
                 vibration_threshold: float = 7.1,  # mm/s RMS (ISO 10816)
                 recommendations: Dict[str, str] = None):
        """
        Inisialisasi failure mode.
        
        Parameters:
        -----------
        name : str
            Nama mode kegagalan
        description : str
            Deskripsi mode kegagalan
        fmea_params : FMEAParameters
            Parameter FMEA
        vibration_threshold : float
            Threshold getaran (mm/s RMS)
        recommendations : dict
            Dictionary rekomendasi berdasarkan risk level
        """
        self.name = name
        self.description = description
        self.fmea_params = fmea_params
        self.vibration_threshold = vibration_threshold
        
        # Default recommendations if not provided
        if recommendations is None:
            self.recommendations = {
                'Low': f'Continue normal monitoring for {name}',
                'Medium': f'Schedule inspection for {name} within 2 weeks',
                'High': f'Plan maintenance for {name} within 1 week',
                'Critical': f'Immediate action required for {name}. Stop pump if safe.'
            }
        else:
            self.recommendations = recommendations
    
    def calculate_dynamic_rpn(self,
                               prob_failure: float,
                               vibration_rms: float) -> Tuple[int, RiskLevel, str]:
        """
        Menghitung RPN dinamis.
        
        Formula:
        O_dyn = min(10, O_base + alpha * P_fail + beta * (V_rms / V_th))
        RPN_dyn = S * O_dyn * D
        
        Parameters:
        -----------
        prob_failure : float
            Probabilitas failure dari model (0-1)
        vibration_rms : float
            Nilai getaran RMS aktual (mm/s)
            
        Returns:
        --------
        rpn : int
            Risk Priority Number dinamis
        risk_level : RiskLevel
            Tingkat risiko
        recommendation : str
            Rekomendasi tindakan
        """
        params = self.fmea_params
        
        # Calculate dynamic occurrence
        vibration_ratio = vibration_rms / self.vibration_threshold
        occurrence_dynamic = (
            params.occurrence_base + 
            params.alpha * prob_failure * 10 +  # Scale prob to 0-10
            params.beta * vibration_ratio
        )
        occurrence_dynamic = min(10, max(1, occurrence_dynamic))  # Clamp to 1-10
        
        # Calculate RPN
        rpn = int(params.severity * occurrence_dynamic * params.detection)
        
        # Determine risk level
        if rpn < 100:
            risk_level = RiskLevel.LOW
        elif rpn < 200:
            risk_level = RiskLevel.MEDIUM
        elif rpn < 300:
            risk_level = RiskLevel.HIGH
        else:
            risk_level = RiskLevel.CRITICAL
        
        # Get recommendation
        recommendation = self.recommendations[risk_level.value]
        
        return rpn, risk_level, recommendation


class DynamicFMEA:
    """
    Sistem Dynamic FMEA untuk pompa sentrifugal.
    """
    
    def __init__(self):
        """
        Inisialisasi sistem FMEA dengan failure modes untuk pompa.
        """
        self.failure_modes = {}
        self._initialize_failure_modes()
        
        print("[FMEA] Dynamic FMEA system initialized")
        print(f"[FMEA] Defined {len(self.failure_modes)} failure modes")
    
    def _initialize_failure_modes(self):
        """
        Mendefinisikan failure modes untuk komponen pompa.
        """
        # 1. Bearing Failure (Inner/Outer Race)
        bearing_fmea = FMEAParameters(
            severity=8,           # High impact - can cause catastrophic failure
            occurrence_base=3,    # Moderate base occurrence
            detection=4,          # Good detectability with vibration monitoring
            alpha=3.0,            # High weight for ML probability
            beta=2.0              # Moderate weight for vibration
        )
        self.failure_modes['pre_bearing'] = FailureMode(
            name='Bearing Degradation',
            description='Degradation of DE or NDE bearing (inner/outer race defect)',
            fmea_params=bearing_fmea,
            vibration_threshold=7.1,
            recommendations={
                'Low': 'Continue vibration monitoring. Schedule next inspection in 3 months.',
                'Medium': 'Increase monitoring frequency to weekly. Schedule bearing inspection within 2 weeks.',
                'High': 'Plan bearing replacement within 1 week. Monitor temperature closely.',
                'Critical': 'CRITICAL: Prepare for immediate shutdown. Bearing replacement required ASAP.'
            }
        )
        
        # 2. Mechanical Seal Failure
        seal_fmea = FMEAParameters(
            severity=6,           # Moderate impact - leakage
            occurrence_base=4,    # Moderate base occurrence
            detection=5,          # Moderate detectability (pressure, flow)
            alpha=2.5,            # Moderate weight for ML probability
            beta=1.5              # Lower weight for vibration (seal less vibration-sensitive)
        )
        self.failure_modes['pre_seal'] = FailureMode(
            name='Mechanical Seal Leakage',
            description='Degradation of mechanical seal causing leakage',
            fmea_params=seal_fmea,
            vibration_threshold=7.1,
            recommendations={
                'Low': 'Monitor seal chamber pressure. Normal inspection schedule.',
                'Medium': 'Check for visible leakage. Schedule seal inspection in 2 weeks.',
                'High': 'Plan seal replacement within 1 week. Monitor flow rate.',
                'Critical': 'CRITICAL: Significant leakage detected. Prepare for seal replacement.'
            }
        )
        
        # 3. Hydraulic Failure (Cavitation)
        hydraulic_fmea = FMEAParameters(
            severity=7,           # High impact - impeller damage
            occurrence_base=3,    # Lower base occurrence
            detection=6,          # Moderate detectability (noise, performance)
            alpha=2.0,            # Moderate weight for ML probability
            beta=3.0              # High weight for vibration (cavitation very noisy)
        )
        self.failure_modes['pre_hydraulic'] = FailureMode(
            name='Cavitation / Hydraulic Anomaly',
            description='Cavitation or flow recirculation causing impeller damage',
            fmea_params=hydraulic_fmea,
            vibration_threshold=7.1,
            recommendations={
                'Low': 'Monitor NPSH margin. Ensure suction conditions stable.',
                'Medium': 'Check suction strainer. Verify NPSH available > required.',
                'High': 'Reduce pump speed or increase suction pressure. Inspect impeller.',
                'Critical': 'CRITICAL: Severe cavitation detected. Reduce load immediately.'
            }
        )
        
        # 4. Normal (Baseline)
        normal_fmea = FMEAParameters(
            severity=1,           # Minimal impact
            occurrence_base=1,    # Very low occurrence
            detection=1,          # Easy to detect (normal operation)
            alpha=1.0,            # Low weight
            beta=1.0              # Low weight
        )
        self.failure_modes['normal'] = FailureMode(
            name='Normal Operation',
            description='Pump operating within normal parameters',
            fmea_params=normal_fmea,
            vibration_threshold=7.1,
            recommendations={
                'Low': 'Continue normal operation and monitoring.',
                'Medium': 'Continue normal operation and monitoring.',
                'High': 'Continue normal operation and monitoring.',
                'Critical': 'Continue normal operation and monitoring.'
            }
        )
    
    def compute_dynamic_rpn(self,
                             condition: str,
                             prob_failure: float,
                             vibration_rms: float) -> Dict[str, any]:
        """
        Menghitung RPN dinamis untuk satu kondisi.
        
        Parameters:
        -----------
        condition : str
            Kondisi pompa ('normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic')
        prob_failure : float
            Probabilitas failure dari model (0-1)
        vibration_rms : float
            Nilai getaran RMS (mm/s)
            
        Returns:
        --------
        result : dict
            Dictionary dengan hasil FMEA
        """
        if condition not in self.failure_modes:
            raise ValueError(f"Unknown condition: {condition}")
        
        failure_mode = self.failure_modes[condition]
        rpn, risk_level, recommendation = failure_mode.calculate_dynamic_rpn(
            prob_failure, vibration_rms
        )
        
        # Calculate individual components
        params = failure_mode.fmea_params
        occurrence_dynamic = min(10, params.occurrence_base + 
                                params.alpha * prob_failure * 10 + 
                                params.beta * (vibration_rms / failure_mode.vibration_threshold))
        
        result = {
            'failure_mode': failure_mode.name,
            'description': failure_mode.description,
            'condition': condition,
            'probability_ml': prob_failure,
            'vibration_rms': vibration_rms,
            'vibration_threshold': failure_mode.vibration_threshold,
            'severity': params.severity,
            'occurrence_base': params.occurrence_base,
            'occurrence_dynamic': round(occurrence_dynamic, 2),
            'detection': params.detection,
            'rpn': rpn,
            'risk_level': risk_level.value,
            'recommendation': recommendation,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        return result
    
    def compute_all_rpn(self,
                        probabilities: Dict[str, float],
                        vibration_rms: float) -> List[Dict[str, any]]:
        """
        Menghitung RPN untuk semua kondisi.
        
        Parameters:
        -----------
        probabilities : dict
            Dictionary probabilitas untuk setiap kondisi
        vibration_rms : float
            Nilai getaran RMS (mm/s)
            
        Returns:
        --------
        results : list
            List dictionary hasil FMEA untuk semua kondisi
        """
        results = []
        
        for condition, prob in probabilities.items():
            if condition in self.failure_modes:
                result = self.compute_dynamic_rpn(condition, prob, vibration_rms)
                results.append(result)
        
        # Sort by RPN (highest risk first)
        results.sort(key=lambda x: x['rpn'], reverse=True)
        
        return results
    
    def get_primary_risk(self,
                         probabilities: Dict[str, float],
                         vibration_rms: float) -> Dict[str, any]:
        """
        Mendapatkan risiko utama (highest RPN).
        
        Parameters:
        -----------
        probabilities : dict
            Dictionary probabilitas untuk setiap kondisi
        vibration_rms : float
            Nilai getaran RMS (mm/s)
            
        Returns:
        --------
        primary_risk : dict
            Dictionary dengan risiko tertinggi
        """
        all_risks = self.compute_all_rpn(probabilities, vibration_rms)
        
        if not all_risks:
            return None
        
        primary = all_risks[0]
        
        # Add comparison with other risks
        primary['all_risks'] = all_risks
        primary['risk_ranking'] = [
            {
                'condition': r['condition'],
                'failure_mode': r['failure_mode'],
                'rpn': r['rpn'],
                'risk_level': r['risk_level']
            }
            for r in all_risks
        ]
        
        return primary
    
    def generate_fmea_report(self,
                              probabilities: Dict[str, float],
                              vibration_rms: float,
                              output_file: str = "output/fmea_report.json") -> str:
        """
        Generate laporan FMEA dalam format JSON.
        
        Parameters:
        -----------
        probabilities : dict
            Dictionary probabilitas untuk setiap kondisi
        vibration_rms : float
            Nilai getaran RMS (mm/s)
        output_file : str
            Path file output
            
        Returns:
        --------
        report_path : str
            Path file laporan
        """
        primary_risk = self.get_primary_risk(probabilities, vibration_rms)
        
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'primary_risk': primary_risk,
            'summary': {
                'highest_rpn': primary_risk['rpn'] if primary_risk else 0,
                'highest_risk_condition': primary_risk['condition'] if primary_risk else 'unknown',
                'overall_risk_level': primary_risk['risk_level'] if primary_risk else 'unknown',
                'immediate_action_required': primary_risk['risk_level'] in ['High', 'Critical'] if primary_risk else False
            }
        }
        
        # Save to JSON
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"[FMEA] FMEA report saved to: {output_file}")
        
        return output_file
    
    def print_risk_assessment(self,
                              probabilities: Dict[str, float],
                              vibration_rms: float):
        """
        Print risk assessment ke console.
        
        Parameters:
        -----------
        probabilities : dict
            Dictionary probabilitas untuk setiap kondisi
        vibration_rms : float
            Nilai getaran RMS (mm/s)
        """
        print("\n" + "=" * 70)
        print("DYNAMIC FMEA RISK ASSESSMENT")
        print("=" * 70)
        
        all_risks = self.compute_all_rpn(probabilities, vibration_rms)
        
        print(f"\\nVibration RMS: {vibration_rms:.2f} mm/s")
        print(f"Threshold: 7.1 mm/s (ISO 10816)")
        print(f"\\nRisk Assessment by Condition:")
        print("-" * 70)
        
        for i, risk in enumerate(all_risks, 1):
            print(f"\\n{i}. {risk['failure_mode']} ({risk['condition']})")
            print(f"   Probability (ML): {risk['probability_ml']:.3f}")
            print(f"   Severity (S): {risk['severity']}")
            print(f"   Occurrence (O): {risk['occurrence_base']} → {risk['occurrence_dynamic']:.1f} (dynamic)")
            print(f"   Detection (D): {risk['detection']}")
            print(f"   RPN: {risk['rpn']}")
            print(f"   Risk Level: {risk['risk_level']}")
            print(f"   Recommendation: {risk['recommendation']}")
        
        print("\\n" + "=" * 70)
        print(f"PRIMARY RISK: {all_risks[0]['failure_mode']}")
        print(f"RPN: {all_risks[0]['rpn']} | Level: {all_risks[0]['risk_level']}")
        print(f"ACTION: {all_risks[0]['recommendation']}")
        print("=" * 70 + "\\n")


def compute_dynamic_rpn(prob_fail: float,
                        vibration_rms: float,
                        vibration_threshold: float = 7.1,
                        O_base: int = 3,
                        S: int = 8,
                        D: int = 4,
                        alpha: float = 3.0,
                        beta: float = 2.0) -> Tuple[int, str, str]:
    """
    Fungsi helper untuk menghitung RPN dinamis (simplified version).
    
    Parameters:
    -----------
    prob_fail : float
        Probabilitas failure (0-1)
    vibration_rms : float
        Getaran RMS (mm/s)
    vibration_threshold : float
        Threshold getaran
    O_base, S, D : int
        Parameter FMEA base
    alpha, beta : float
        Bobot untuk probabilitas dan vibrasi
        
    Returns:
    --------
    rpn : int
        Risk Priority Number
    risk_level : str
        Tingkat risiko
    recommendation : str
        Rekomendasi tindakan
    """
    # Calculate dynamic occurrence
    O_dyn = min(10, O_base + alpha * prob_fail * 10 + beta * (vibration_rms / vibration_threshold))
    
    # Calculate RPN
    rpn = int(S * O_dyn * D)
    
    # Determine risk level
    if rpn < 100:
        risk_level = "Low"
        recommendation = "Continue normal monitoring"
    elif rpn < 200:
        risk_level = "Medium"
        recommendation = "Schedule inspection within 2 weeks"
    elif rpn < 300:
        risk_level = "High"
        recommendation = "Plan maintenance within 1 week"
    else:
        risk_level = "Critical"
        recommendation = "Immediate action required - consider shutdown"
    
    return rpn, risk_level, recommendation


def main_fmea_demo():
    """
    Demo penggunaan Dynamic FMEA.
    """
    print("=" * 60)
    print("DYNAMIC FMEA DEMO")
    print("=" * 60)
    
    # Initialize FMEA system
    fmea = DynamicFMEA()
    
    # Example probabilities from LSTM model
    example_probs = {
        'normal': 0.15,
        'pre_bearing': 0.65,
        'pre_seal': 0.12,
        'pre_hydraulic': 0.08
    }
    
    # Example vibration
    vibration_rms = 8.5  # mm/s (above threshold)
    
    # Print assessment
    fmea.print_risk_assessment(example_probs, vibration_rms)
    
    # Generate report
    fmea.generate_fmea_report(example_probs, vibration_rms)
    
    print("Demo completed!")


if __name__ == "__main__":
    main_fmea_demo()
