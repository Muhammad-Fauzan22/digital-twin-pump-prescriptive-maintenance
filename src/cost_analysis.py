"""
cost_analysis.py
================
Cost-Benefit Analysis module untuk pemeliharaan prediktif.
Menghitung ROI, biaya operasional, dan keputusan maintenance optimal.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class CostParameters:
    """Parameter biaya untuk analisis."""
    # Biaya komponen
    bearing_cost: float = 2000.0          # USD
    seal_cost: float = 1500.0             # USD
    impeller_cost: float = 5000.0         # USD
    motor_cost: float = 15000.0           # USD
    casing_cost: float = 8000.0            # USD
    
    # Biaya tenaga kerja
    technician_hourly_rate: float = 50.0   # USD/hour
    engineer_hourly_rate: float = 100.0    # USD/hour
    
    # Biaya operasional
    electricity_cost_per_kwh: float = 0.12  # USD/kWh
    downtime_cost_per_hour: float = 500.0    # USD/hour (production loss)
    
    # Biaya inspeksi dan monitoring
    sensor_installation_cost: float = 5000.0  # USD (one-time)
    monitoring_annual_cost: float = 2000.0      # USD/year
    
    # Faktor degradasi
    bearing_lifetime_hours: float = 20000.0   # hours
    seal_lifetime_hours: float = 15000.0       # hours
    impeller_lifetime_hours: float = 30000.0   # hours


@dataclass
class MaintenanceRecord:
    """Record pemeliharaan."""
    date: datetime
    maintenance_type: str  # preventive, corrective, predictive
    component: str
    cost: float
    downtime_hours: float
    description: str


@dataclass
class FailureRecord:
    """Record kegagalan."""
    date: datetime
    component: str
    failure_mode: str
    downtime_hours: float
    repair_cost: float
    production_loss: float


class CostBenefitAnalyzer:
    """
    Analyzer untuk cost-benefit analysis maintenance decisions.
    """
    
    def __init__(self, params: Optional[CostParameters] = None):
        """
        Inisialisasi analyzer.
        
        Parameters:
        -----------
        params : CostParameters
            Parameter biaya
        """
        self.params = params or CostParameters()
        
        # Historical records
        self.maintenance_records: List[MaintenanceRecord] = []
        self.failure_records: List[FailureRecord] = []
        
        # Component specifications
        self.components = {
            'bearing': {
                'lifetime': self.params.bearing_lifetime_hours,
                'replacement_cost': self.params.bearing_cost,
                'labor_hours': 4,
                'failure_mode': 'bearing_failure'
            },
            'seal': {
                'lifetime': self.params.seal_lifetime_hours,
                'replacement_cost': self.params.seal_cost,
                'labor_hours': 6,
                'failure_mode': 'seal_failure'
            },
            'impeller': {
                'lifetime': self.params.impeller_lifetime_hours,
                'replacement_cost': self.params.impeller_cost,
                'labor_hours': 12,
                'failure_mode': 'impeller_failure'
            }
        }
        
        logger.info("[Cost] Cost-Benefit Analyzer initialized")
    
    def calculate_preventive_cost(self, 
                                  component: str, 
                                  operating_hours: float) -> float:
        """
        Hitung biaya preventive maintenance.
        
        Parameters:
        -----------
        component : str
            Nama komponen
        operating_hours : float
            Jam operasi
            
        Returns:
        --------
        cost : float
            Total biaya preventive
        """
        if component not in self.components:
            return 0
        
        spec = self.components[component]
        
        # Number of replacements needed
        n_replacements = operating_hours / spec['lifetime']
        
        # Component cost
        component_cost = n_replacements * spec['replacement_cost']
        
        # Labor cost
        labor_cost = n_replacements * spec['labor_hours'] * self.params.technician_hourly_rate
        
        return component_cost + labor_cost
    
    def calculate_predictive_cost(self,
                                  component: str,
                                  operating_hours: float,
                                  prediction_accuracy: float = 0.85) -> float:
        """
        Hitung biaya predictive maintenance.
        
        Parameters:
        -----------
        component : str
            Nama komponen
        operating_hours : float
            Jam operasi
        prediction_accuracy : float
            Akurasi prediksi
            
        Returns:
        --------
        cost : float
            Total biaya predictive
        """
        # Monitoring cost (annual)
        monitoring_annual = self.params.monitoring_annual_cost
        years = operating_hours / 8760  # hours per year
        monitoring_cost = monitoring_annual * years + self.params.sensor_installation_cost
        
        # Reduced maintenance due to predictive approach
        # Assuming we can predict failures 30% earlier on average
        preventive_cost = self.calculate_preventive_cost(component, operating_hours)
        predictive_maintenance_cost = preventive_cost * (1 - prediction_accuracy * 0.3)
        
        return monitoring_cost + predictive_maintenance_cost
    
    def calculate_corrective_cost(self,
                                  component: str,
                                  operating_hours: float,
                                  failure_rate: float = 0.1) -> float:
        """
        Hitung biaya corrective (reactive) maintenance.
        
        Parameters:
        -----------
        component : str
            Nama komponen
        operating_hours : float
            Jam operasi
        failure_rate : float
            Failure rate per year
            
        Returns:
        --------
        cost : float
            Total biaya corrective
        """
        if component not in self.components:
            return 0
        
        spec = self.components[component]
        
        # Number of failures
        years = operating_hours / 8760
        n_failures = years * failure_rate
        
        # Emergency repair cost (2x normal)
        repair_cost = n_failures * spec['replacement_cost'] * 2
        
        # Emergency labor (1.5x normal + overtime)
        labor_cost = n_failures * spec['labor_hours'] * self.params.technician_hourly_rate * 1.5
        
        # Downtime cost
        downtime_cost = n_failures * 8 * self.params.downtime_cost_per_hour  # 8 hours avg
        
        return repair_cost + labor_cost + downtime_cost
    
    def calculate_total_cost_of_ownership(self,
                                          operating_hours: float = 87600,
                                          approach: str = 'predictive') -> Dict:
        """
        Hitung total cost of ownership untuk different maintenance approaches.
        
        Parameters:
        -----------
        operating_hours : float
            Total jam operasi (default: 10 years)
        approach : str
            'preventive', 'predictive', atau 'corrective'
            
        Returns:
        --------
        cost_breakdown : dict
            Breakdown biaya
        """
        total_cost = 0
        breakdown = {}
        
        for component in self.components:
            if approach == 'preventive':
                cost = self.calculate_preventive_cost(component, operating_hours)
            elif approach == 'predictive':
                cost = self.calculate_predictive_cost(component, operating_hours)
            else:  # corrective
                cost = self.calculate_corrective_cost(component, operating_hours)
            
            breakdown[component] = cost
            total_cost += cost
        
        # Add operational costs
        operational_cost = self.calculate_operational_cost(operating_hours)
        breakdown['operational'] = operational_cost
        total_cost += operational_cost
        
        breakdown['total'] = total_cost
        
        return breakdown
    
    def calculate_operational_cost(self, operating_hours: float) -> float:
        """
        Hitung biaya operasional (listrik, dll).
        
        Parameters:
        -----------
        operating_hours : float
            Jam operasi
            
        Returns:
        --------
        cost : float
            Biaya operasional
        """
        # Assume 15 kW motor, 80% loading
        power_kw = 15 * 0.8
        energy_kwh = power_kw * operating_hours
        
        return energy_kwh * self.params.electricity_cost_per_kwh
    
    def calculate_roi(self,
                      investment_cost: float,
                      operating_hours: float,
                      savings_percent: float = 0.25) -> Dict:
        """
        Hitung ROI dari predictive maintenance.
        
        Parameters:
        -----------
        investment_cost : float
            Biaya investasi (sensor, sistem)
        operating_hours : float
            Jam operasi
        savings_percent : float
            Persentase penghematan
            
        Returns:
        --------
        roi : dict
            ROI metrics
        """
        # Calculate baseline (corrective) cost
        baseline_cost = self.calculate_total_cost_of_ownership(
            operating_hours, 'corrective'
        )['total']
        
        # Calculate predictive cost
        predictive_cost = self.calculate_total_cost_of_ownership(
            operating_hours, 'predictive'
        )['total']
        
        # Calculate savings
        annual_savings = (baseline_cost - predictive_cost) / (operating_hours / 8760)
        
        # ROI
        roi_percent = (annual_savings - investment_cost) / investment_cost * 100
        
        # Payback period
        payback_years = investment_cost / annual_savings if annual_savings > 0 else float('inf')
        
        return {
            'investment_cost': investment_cost,
            'baseline_cost': baseline_cost,
            'predictive_cost': predictive_cost,
            'annual_savings': annual_savings,
            'savings_percent': savings_percent * 100,
            'roi_percent': roi_percent,
            'payback_years': payback_years,
            'npv': self._calculate_npv(annual_savings, investment_cost, years=10)
        }
    
    def _calculate_npv(self, 
                       annual_cash_flow: float, 
                       initial_investment: float, 
                       years: int,
                       discount_rate: float = 0.1) -> float:
        """
        Hitung Net Present Value.
        
        Parameters:
        -----------
        annual_cash_flow : float
            Arus kas tahunan
        initial_investment : float
            Investasi awal
        years : int
            Jumlah tahun
        discount_rate : float
            Discount rate
            
        Returns:
        --------
        npv : float
            NPV
        """
        npv = -initial_investment
        
        for year in range(1, years + 1):
            npv += annual_cash_flow / ((1 + discount_rate) ** year)
        
        return npv
    
    def generate_comparison_report(self,
                                   operating_hours: float = 87600) -> pd.DataFrame:
        """
        Generate perbandingan biaya maintenance approaches.
        
        Parameters:
        -----------
        operating_hours : float
            Jam operasi
            
        Returns:
        --------
        report : pd.DataFrame
            Laporan perbandingan
        """
        approaches = ['corrective', 'preventive', 'predictive']
        
        data = []
        for approach in approaches:
            costs = self.calculate_total_cost_of_ownership(operating_hours, approach)
            
            data.append({
                'Approach': approach.capitalize(),
                'Bearing Cost': costs.get('bearing', 0),
                'Seal Cost': costs.get('seal', 0),
                'Impeller Cost': costs.get('impeller', 0),
                'Operational Cost': costs.get('operational', 0),
                'Total Cost': costs['total'],
                'Annual Cost': costs['total'] / (operating_hours / 8760)
            })
        
        df = pd.DataFrame(data)
        
        # Add savings column (relative to corrective)
        baseline = df[df['Approach'] == 'Corrective']['Total Cost'].values[0]
        df['Savings vs Corrective'] = baseline - df['Total Cost']
        df['Savings %'] = (df['Savings vs Corrective'] / baseline * 100).round(1)
        
        return df
    
    def add_maintenance_record(self, record: MaintenanceRecord):
        """Tambah record pemeliharaan."""
        self.maintenance_records.append(record)
    
    def add_failure_record(self, record: FailureRecord):
        """Tambah record kegagalan."""
        self.failure_records.append(record)
    
    def calculate_historical_costs(self) -> Dict:
        """
        Hitung biaya dari record historis.
        
        Returns:
        --------
        costs : dict
            Biaya historis
        """
        maintenance_cost = sum(r.cost for r in self.maintenance_records)
        failure_cost = sum(r.repair_cost + r.production_loss for r in self.failure_records)
        
        total_downtime = sum(r.downtime_hours for r in self.maintenance_records + self.failure_records)
        
        return {
            'maintenance_cost': maintenance_cost,
            'failure_cost': failure_cost,
            'total_cost': maintenance_cost + failure_cost,
            'total_downtime_hours': total_downtime,
            'n_maintenance': len(self.maintenance_records),
            'n_failures': len(self.failure_records)
        }
    
    def generate_recommendation(self,
                                current_condition: str,
                                rul: int,
                                rpn: float) -> Dict:
        """
        Generate rekomendasi maintenance dengan analisis biaya.
        
        Parameters:
        -----------
        current_condition : str
            Kondisi saat ini
        rul : int
            Remaining useful life (days)
        rpn : float
            Risk priority number
            
        Returns:
        --------
        recommendation : dict
            Rekomendasi dengan justifikasi biaya
        """
        recommendations = {}
        
        # Based on RPN
        if rpn > 200:
            # High risk - immediate action
            action = "emergency_replacement"
            cost = self.params.bearing_cost * 2 + 5000  # Emergency premium
            priority = "CRITICAL"
        elif rpn > 100:
            # Medium risk - plan for replacement
            action = "planned_replacement"
            cost = self.params.bearing_cost * 1.5
            priority = "HIGH"
        elif rpn > 50:
            # Low risk - monitor closely
            action = "increased_monitoring"
            cost = 500
            priority = "MEDIUM"
        else:
            # Minimal risk - continue normal operation
            action = "normal_monitoring"
            cost = 0
            priority = "LOW"
        
        # Add RUL-based recommendation
        if rul < 30:
            rul_action = "immediate_replacement"
            rul_priority = "CRITICAL"
        elif rul < 90:
            rul_action = "schedule_replacement"
            rul_priority = "HIGH"
        else:
            rul_action = "continue_monitoring"
            rul_priority = "NORMAL"
        
        # Final recommendation (take the worse case)
        if priority == "CRITICAL" or rul_priority == "CRITICAL":
            final_priority = "CRITICAL"
            final_action = action if rpn > rul * 2 else rul_action
        elif priority == "HIGH" or rul_priority == "HIGH":
            final_priority = "HIGH"
            final_action = action
        else:
            final_priority = priority
            final_action = action
        
        # Calculate projected costs
        if final_action == "emergency_replacement":
            projected_cost = self.params.bearing_cost * 2
        elif final_action == "planned_replacement":
            projected_cost = self.params.bearing_cost * 1.5
        elif final_action == "schedule_replacement":
            projected_cost = self.params.seal_cost
        else:
            projected_cost = cost
        
        recommendations = {
            'action': final_action,
            'priority': final_priority,
            'estimated_cost': projected_cost,
            'estimated_downtime_hours': projected_cost / self.params.downtime_cost_per_hour * 0.5,
            'rpn_based': {'action': action, 'priority': priority},
            'rul_based': {'action': rul_action, 'priority': rul_priority},
            'justification': f"Condition: {current_condition}, RUL: {rul} days, RPN: {rpn:.1f}"
        }
        
        return recommendations


def run_cost_analysis() -> Dict:
    """
    Run full cost analysis.
    
    Returns:
    --------
    results : dict
        Analysis results
    """
    print("=" * 60)
    print("COST-BENEFIT ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer
    params = CostParameters()
    analyzer = CostBenefitAnalyzer(params)
    
    # Operating hours (10 years)
    operating_hours = 87600
    
    # Generate comparison report
    report = analyzer.generate_comparison_report(operating_hours)
    
    print("\nMaintenance Cost Comparison (10 years):")
    print(report.to_string(index=False))
    
    # Calculate ROI
    investment = 50000  # $50k for digital twin system
    roi = analyzer.calculate_roi(investment, operating_hours, savings_percent=0.25)
    
    print("\n" + "=" * 60)
    print("ROI ANALYSIS")
    print("=" * 60)
    print(f"Investment Cost: ${roi['investment_cost']:,.0f}")
    print(f"Baseline Cost (Corrective): ${roi['baseline_cost']:,.0f}")
    print(f"Predictive Cost: ${roi['predictive_cost']:,.0f}")
    print(f"Annual Savings: ${roi['annual_savings']:,.0f}")
    print(f"ROI: {roi['roi_percent']:.1f}%")
    print(f"Payback Period: {roi['payback_years']:.1f} years")
    print(f"NPV (10 years): ${roi['npv']:,.0f}")
    
    # Sample recommendation
    print("\n" + "=" * 60)
    print("SAMPLE RECOMMENDATION")
    print("=" * 60)
    
    recommendation = analyzer.generate_recommendation(
        current_condition='pre_bearing',
        rul=60,
        rpn=150
    )
    
    print(f"Recommended Action: {recommendation['action']}")
    print(f"Priority: {recommendation['priority']}")
    print(f"Estimated Cost: ${recommendation['estimated_cost']:,.0f}")
    print(f"Estimated Downtime: {recommendation['estimated_downtime_hours']:.1f} hours")
    print(f"Justification: {recommendation['justification']}")
    
    return {
        'comparison_report': report,
        'roi': roi,
        'sample_recommendation': recommendation
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    results = run_cost_analysis()
    
    print("\nCost analysis completed!")
