"""
visualization.py
==============
Modul untuk visualisasi 3D interaktif menggunakan PyVista.
Menampilkan model pompa dengan overlay informasi kondisi, probabilitas, dan RPN.
"""

import os
import numpy as np
import pandas as pd
import pyvista as pv
import vtk
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

try:
    from .config import (
        PUMP_CONFIG,
        VIZ_CONFIG,
        OUTPUT_DIR,
        FMEA_CONFIG
    )
    from .dynamic_fmea import FMEAResult, RiskLevel
except ImportError:
    from src.config import (
        PUMP_CONFIG,
        VIZ_CONFIG,
        OUTPUT_DIR,
        FMEA_CONFIG
    )
    from src.dynamic_fmea import FMEAResult, RiskLevel


logger = logging.getLogger(__name__)


class PumpVisualizer:
    """
    Kelas untuk visualisasi 3D pompa sentrifugal dengan PyVista.
    """
    
    def __init__(self, 
                 step_file: str = None,
                 vtk_file: str = None):
        """
        Inisialisasi visualizer.
        
        Parameters:
        -----------
        step_file : str
            Path ke file STEP model 3D
        vtk_file : str
            Path ke file VTK hasil CFD
        """
        self.step_file = step_file
        self.vtk_file = vtk_file
        self.plotter = None
        self.mesh = None
        self.cfd_data = None
        
        # Color mapping untuk kondisi
        self.condition_colors = {
            'normal': VIZ_CONFIG['color_map']['normal'],      # Green
            'pre_bearing': VIZ_CONFIG['color_map']['pre_bearing'],  # Red
            'pre_seal': VIZ_CONFIG['color_map']['pre_seal'],  # Orange
            'pre_hydraulic': VIZ_CONFIG['color_map']['pre_hydraulic'],  # Purple
        }
        
        logger.info("PumpVisualizer initialized")
    
    def load_step_model(self, step_file: str = None) -> bool:
        """
        Load model 3D dari file STEP.
        
        Parameters:
        -----------
        step_file : str
            Path ke file STEP
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        if step_file is None:
            step_file = self.step_file
        
        if step_file is None or not os.path.exists(step_file):
            logger.warning(f"STEP file not found: {step_file}")
            return False
        
        try:
            # PyVista dapat membaca STEP melalui VTK
            # Namun STEP support terbatas, mungkin perlu konversi
            self.mesh = pv.read(step_file)
            logger.info(f"Loaded STEP model: {step_file}")
            logger.info(f"Mesh info: {self.mesh.n_points} points, {self.mesh.n_cells} cells")
            return True
        except Exception as e:
            logger.error(f"Error loading STEP file: {str(e)}")
            # Fallback: create simple pump geometry
            self._create_simple_pump()
            return True
    
    def _create_simple_pump(self):
        """
        Create simple pump geometry jika STEP file tidak tersedia.
        """
        logger.info("Creating simple pump geometry...")
        
        # Create volute casing (torus-like)
        casing = pv.Cylinder(radius=0.15, height=0.3, resolution=50)
        casing = casing.triangulate()
        
        # Create impeller (smaller cylinder inside)
        impeller = pv.Cylinder(radius=0.1, height=0.05, resolution=30)
        impeller = impeller.triangulate()
        impeller.translate([0, 0, 0.1])
        
        # Create shaft
        shaft = pv.Cylinder(radius=0.02, height=0.5, resolution=20)
        shaft = shaft.triangulate()
        
        # Create bearings (two cylinders)
        bearing_de = pv.Cylinder(radius=0.04, height=0.02, resolution=20)
        bearing_de = bearing_de.triangulate()
        bearing_de.translate([0, 0, 0.2])
        
        bearing_nde = pv.Cylinder(radius=0.04, height=0.02, resolution=20)
        bearing_nde = bearing_nde.triangulate()
        bearing_nde.translate([0, 0, -0.2])
        
        # Merge all parts
        self.mesh = casing.merge([impeller, shaft, bearing_de, bearing_nde])
        
        logger.info(f"Simple pump geometry created: {self.mesh.n_points} points")
    
    def load_cfd_data(self, vtk_file: str = None) -> bool:
        """
        Load data CFD dari file VTK.
        
        Parameters:
        -----------
        vtk_file : str
            Path ke file VTK
            
        Returns:
        --------
        success : bool
            True jika berhasil
        """
        if vtk_file is None:
            vtk_file = self.vtk_file
        
        if vtk_file is None or not os.path.exists(vtk_file):
            logger.warning(f"VTK file not found: {vtk_file}")
            return False
        
        try:
            self.cfd_data = pv.read(vtk_file)
            logger.info(f"Loaded CFD data: {vtk_file}")
            logger.info(f"Data arrays: {self.cfd_data.array_names}")
            return True
        except Exception as e:
            logger.error(f"Error loading VTK file: {str(e)}")
            return False
    
    def color_by_condition(self, condition: str):
        """
        Warna model berdasarkan kondisi pompa.
        
        Parameters:
        -----------
        condition : str
            Kondisi pompa (normal, pre_bearing, pre_seal, pre_hydraulic)
        """
        if self.mesh is None:
            logger.warning("No mesh loaded")
            return
        
        color = self.condition_colors.get(condition, '#808080')
        
        # Convert hex to RGB
        color_rgb = [int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
        
        # Apply color to mesh
        self.mesh['color'] = [color_rgb] * self.mesh.n_points
        
        logger.info(f"Applied color for condition: {condition} ({color})")
    
    def create_scalar_field(self, 
                           values: np.ndarray,
                           field_name: str = 'pressure'):
        """
        Create scalar field pada mesh untuk visualisasi.
        
        Parameters:
        -----------
        values : np.ndarray
            Nilai scalar untuk setiap point
        field_name : str
            Nama field
        """
        if self.mesh is None:
            logger.warning("No mesh loaded")
            return
        
        if len(values) != self.mesh.n_points:
            # Interpolate atau resize
            logger.warning(f"Value count ({len(values)}) != mesh points ({self.mesh.n_points})")
            # Simple approach: repeat or truncate
            if len(values) < self.mesh.n_points:
                values = np.resize(values, self.mesh.n_points)
            else:
                values = values[:self.mesh.n_points]
        
        self.mesh[field_name] = values
    
    def setup_plotter(self, 
                     window_size: Tuple[int, int] = (1200, 800),
                     background_color: str = 'white'):
        """
        Setup PyVista plotter.
        
        Parameters:
        -----------
        window_size : tuple
            Ukuran window (width, height)
        background_color : str
            Warna background
        """
        self.plotter = pv.Plotter(window_size=window_size)
        self.plotter.set_background(background_color)
        
        logger.info(f"Plotter setup: {window_size}")
    
    def add_pump_mesh(self, 
                     condition: str = 'normal',
                     show_edges: bool = True,
                     opacity: float = 0.8):
        """
        Tambahkan mesh pompa ke plotter.
        
        Parameters:
        -----------
        condition : str
            Kondisi untuk warna
        show_edges : bool
            Tampilkan edges
        opacity : float
            Opacity mesh
        """
        if self.mesh is None:
            self._create_simple_pump()
        
        if self.plotter is None:
            self.setup_plotter()
        
        # Color by condition
        color = self.condition_colors.get(condition, '#808080')
        
        # Add mesh to plotter
        self.plotter.add_mesh(
            self.mesh,
            color=color,
            show_edges=show_edges,
            opacity=opacity,
            smooth_shading=True,
            specular=0.5,
            specular_power=10
        )
        
        logger.info(f"Added pump mesh with condition: {condition}")
    
    def add_cfd_contour(self, 
                       field_name: str = 'pressure',
                       n_contours: int = 10):
        """
        Tambahkan kontur CFD ke plotter.
        
        Parameters:
        -----------
        field_name : str
            Nama field scalar
        n_contours : int
            Jumlah kontur
        """
        if self.cfd_data is None:
            logger.warning("No CFD data loaded")
            return
        
        if self.plotter is None:
            self.setup_plotter()
        
        # Add contour
        contours = self.cfd_data.contour(n_contours, scalars=field_name)
        
        self.plotter.add_mesh(
            contours,
            scalars=field_name,
            cmap='jet',
            show_scalar_bar=True,
            scalar_bar_args={'title': field_name}
        )
        
        logger.info(f"Added CFD contour: {field_name}")
    
    def add_text_overlay(self,
                        text: str,
                        position: Tuple[float, float] = (0.02, 0.98),
                        font_size: int = 12,
                        color: str = 'black'):
        """
        Tambahkan teks overlay ke plotter.
        
        Parameters:
        -----------
        text : str
            Teks yang ditampilkan
        position : tuple
            Posisi (x, y) dalam normalized coordinates
        font_size : int
            Ukuran font
        color : str
            Warna teks
        """
        if self.plotter is None:
            self.setup_plotter()
        
        self.plotter.add_text(
            text,
            position=position,
            font_size=font_size,
            color=color,
            font='arial'
        )
    
    def add_info_panel(self,
                      condition: str,
                      probabilities: np.ndarray,
                      rpn: float,
                      risk_level: str,
                      recommendation: str):
        """
        Tambahkan panel informasi dengan data kondisi.
        
        Parameters:
        -----------
        condition : str
            Kondisi saat ini
        probabilities : np.ndarray
            Probabilitas untuk setiap kondisi
        rpn : float
            Risk Priority Number
        risk_level : str
            Tingkat risiko
        recommendation : str
            Rekomendasi tindakan
        """
        if self.plotter is None:
            self.setup_plotter()
        
        # Format probabilities
        prob_text = "\\n".join([
            f"  {cond}: {prob:.1%}" 
            for cond, prob in zip(
                ['Normal', 'Pre-Bearing', 'Pre-Seal', 'Pre-Hydraulic'],
                probabilities
            )
        ])
        
        # Create info text
        info_text = f"""POMPA {PUMP_CONFIG['name']}
{'='*40}
KONDISI: {condition.upper()}
RPN: {rpn:.1f} [{risk_level.upper()}]

PROBABILITAS:
{prob_text}

REKOMENDASI:
{recommendation[:100]}...
"""
        
        self.add_text_overlay(
            info_text,
            position=(0.02, 0.95),
            font_size=10,
            color='black'
        )
    
    def add_scalar_bar(self,
                      title: str = 'Pressure',
                      cmap: str = 'jet',
                      n_labels: int = 5):
        """
        Tambahkan scalar bar untuk kontur.
        
        Parameters:
        -----------
        title : str
            Judul scalar bar
        cmap : str
            Colormap
        n_labels : int
            Jumlah label
        """
        if self.plotter is None:
            return
        
        self.plotter.add_scalar_bar(
            title=title,
            n_labels=n_labels,
            italic=False,
            bold=True,
            title_font_size=12,
            label_font_size=10,
            position_x=0.85,
            position_y=0.05,
            width=0.1,
            height=0.5
        )
    
    def add_axes(self):
        """
        Tambahkan axes orientation marker.
        """
        if self.plotter is None:
            return
        
        self.plotter.add_axes(
            line_width=5,
            color='black',
            xlabel='X',
            ylabel='Y',
            zlabel='Z'
        )
    
    def show(self, 
            interactive: bool = True,
            screenshot: str = None,
            auto_close: bool = False):
        """
        Tampilkan visualisasi.
        
        Parameters:
        -----------
        interactive : bool
            Mode interaktif
        screenshot : str
            Path untuk menyimpan screenshot
        auto_close : bool
            Auto close setelah screenshot
        """
        if self.plotter is None:
            logger.error("Plotter not initialized")
            return
        
        # Add axes
        self.add_axes()
        
        # Set camera
        self.plotter.camera_position = 'iso'
        self.plotter.reset_camera()
        
        # Show
        if screenshot:
            self.plotter.show(
                interactive=interactive,
                auto_close=auto_close,
                screenshot=screenshot
            )
            logger.info(f"Screenshot saved: {screenshot}")
        else:
            self.plotter.show(interactive=interactive)
    
    def close(self):
        """
        Close plotter.
        """
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None
            logger.info("Plotter closed")


def visualize_pump_condition(condition: str = 'normal',
                            probabilities: np.ndarray = None,
                            rpn: float = 0.0,
                            risk_level: str = 'low',
                            recommendation: str = '',
                            step_file: str = None,
                            screenshot: str = None,
                            show: bool = True) -> PumpVisualizer:
    """
    Fungsi helper untuk visualisasi kondisi pompa.
    
    Parameters:
    -----------
    condition : str
        Kondisi pompa
    probabilities : np.ndarray
        Probabilitas untuk setiap kondisi
    rpn : float
        Risk Priority Number
    risk_level : str
        Tingkat risiko
    recommendation : str
        Rekomendasi tindakan
    step_file : str
        Path ke file STEP
    screenshot : str
        Path untuk screenshot
    show : bool
        Tampilkan visualisasi
        
    Returns:
    --------
    visualizer : PumpVisualizer
        Instance visualizer
    """
    logger.info("=" * 60)
    logger.info("3D VISUALIZATION")
    logger.info("=" * 60)
    
    # Create visualizer
    viz = PumpVisualizer(step_file=step_file)
    
    # Load model
    if step_file and os.path.exists(step_file):
        viz.load_step_model(step_file)
    else:
        viz._create_simple_pump()
    
    # Setup plotter
    viz.setup_plotter()
    
    # Add pump mesh with condition color
    viz.add_pump_mesh(condition=condition, show_edges=True, opacity=0.9)
    
    # Add info panel
    if probabilities is not None:
        viz.add_info_panel(
            condition=condition,
            probabilities=probabilities,
            rpn=rpn,
            risk_level=risk_level,
            recommendation=recommendation
        )
    
    # Show
    if show:
        if screenshot is None:
            screenshot = str(OUTPUT_DIR / 'pump_visualization.png')
        
        viz.show(
            interactive=True,
            screenshot=screenshot,
            auto_close=False
        )
    
    logger.info("=" * 60)
    
    return viz


def create_2d_dashboard(sensor_data: pd.DataFrame,
                       predictions: np.ndarray,
                       fmea_results: List,
                       save_path: str = None):
    """
    Create 2D dashboard dengan matplotlib.
    
    Parameters:
    -----------
    sensor_data : pd.DataFrame
        Data sensor
    predictions : np.ndarray
        Prediksi model
    fmea_results : list
        List hasil FMEA
    save_path : str
        Path untuk menyimpan dashboard
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Time series plot - Vibration
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(sensor_data['time'], sensor_data['vibration_rms'], 
            label='Vibration RMS', color='blue')
    ax1.axhline(y=FMEA_CONFIG['vibration_threshold'], color='r', 
               linestyle='--', label='Threshold')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Vibration (mm/s)')
    ax1.set_title('Vibration Trend')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Probability distribution
    ax2 = fig.add_subplot(gs[1, 0])
    conditions = ['Normal', 'Pre-Bearing', 'Pre-Seal', 'Pre-Hydraulic']
    colors = ['green', 'red', 'orange', 'purple']
    ax2.bar(conditions, predictions[-1], color=colors)
    ax2.set_ylabel('Probability')
    ax2.set_title('Current Condition Probabilities')
    ax2.set_ylim([0, 1])
    
    # 3. RPN Gauge
    ax3 = fig.add_subplot(gs[1, 1])
    rpn = fmea_results[0].rpn if fmea_results else 0
    risk_level = fmea_results[0].risk_level if fmea_results else 'low'
    
    # Create gauge
    theta = np.linspace(0, np.pi, 100)
    r = np.ones_like(theta)
    ax3.fill_between(theta, 0, r, where=(theta < np.pi/3), 
                    color='green', alpha=0.3)
    ax3.fill_between(theta, 0, r, where=((theta >= np.pi/3) & (theta < 2*np.pi/3)), 
                    color='yellow', alpha=0.3)
    ax3.fill_between(theta, 0, r, where=(theta >= 2*np.pi/3), 
                    color='red', alpha=0.3)
    
    # Add needle
    rpn_angle = min(rpn / 400 * np.pi, np.pi)
    ax3.annotate('', xy=(rpn_angle, 0.8), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', lw=3, color='black'))
    ax3.set_xlim([-1.2, 1.2])
    ax3.set_ylim([-0.2, 1.2])
    ax3.set_aspect('equal')
    ax3.axis('off')
    ax3.set_title(f'RPN: {rpn:.1f} ({risk_level.upper()})')
    
    # 4. Feature importance / radar chart
    ax4 = fig.add_subplot(gs[1, 2], projection='polar')
    features = ['Vib RMS', 'Kurtosis', 'TDH', 'Efficiency', 'NPSH', 'Temp']
    values = [
        sensor_data['vibration_rms'].iloc[-1] / 10,
        sensor_data['vibration_kurtosis'].iloc[-1] / 10,
        sensor_data['tdh_m'].iloc[-1] / 60,
        sensor_data['efficiency'].iloc[-1],
        sensor_data['npsh_margin_m'].iloc[-1] / 10,
        sensor_data['bearing_temp_c'].iloc[-1] / 100
    ]
    values = np.clip(values, 0, 1)
    
    angles = np.linspace(0, 2*np.pi, len(features), endpoint=False)
    values = np.concatenate((values, [values[0]]))
    angles = np.concatenate((angles, [angles[0]]))
    
    ax4.plot(angles, values, 'o-', linewidth=2, color='blue')
    ax4.fill(angles, values, alpha=0.25, color='blue')
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(features)
    ax4.set_ylim([0, 1])
    ax4.set_title('Feature Profile')
    
    # 5. Recommendation text
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    recommendation = fmea_results[0].recommendation if fmea_results else "No recommendation"
    ax5.text(0.1, 0.5, f"RECOMMENDATION:\\n{recommendation}", 
            fontsize=12, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Digital Twin Dashboard - Pump {PUMP_CONFIG["name"]}', 
                fontsize=16, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Dashboard saved: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test visualization
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy data
    probabilities = np.array([0.1, 0.7, 0.15, 0.05])
    
    viz = visualize_pump_condition(
        condition='pre_bearing',
        probabilities=probabilities,
        rpn=245.3,
        risk_level='high',
        recommendation='Penggantian bearing direkomendasikan dalam 2 minggu.',
        show=True
    )
