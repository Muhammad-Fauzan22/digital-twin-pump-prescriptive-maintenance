"""
visualization.py
================
Modul untuk visualisasi 3D interaktif pompa sentrifugal menggunakan PyVista.
Fitur:
- Display model pompa dengan warna berdasarkan kondisi
- Overlay informasi: probabilitas, RPN, rekomendasi
- Kontur tekanan dari data CFD
- Screenshot dan export

Output: Jendela interaktif PyVista, screenshot.png
"""

import os
import numpy as np
import pandas as pd
import pyvista as pv
from pyvista import examples
import vtk
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


class PumpVisualizer:
    """
    Visualizer 3D untuk pompa sentrifugal dengan PyVista.
    """
    
    # Color scheme for conditions
    CONDITION_COLORS = {
        'normal': '#00FF00',        # Green
        'pre_bearing': '#FFA500',   # Orange
        'pre_seal': '#FFFF00',      # Yellow
        'pre_hydraulic': '#FF0000', # Red
        'unknown': '#808080'        # Gray
    }
    
    # Risk level colors
    RISK_COLORS = {
        'Low': '#00FF00',
        'Medium': '#FFFF00',
        'High': '#FFA500',
        'Critical': '#FF0000'
    }
    
    def __init__(self,
                 window_size: Tuple[int, int] = (1200, 800),
                 background_color: str = '#1E1E1E',
                 show_axes: bool = True):
        """
        Inisialisasi visualizer.
        
        Parameters:
        -----------
        window_size : tuple
            Ukuran jendela (width, height)
        background_color : str
            Warna background
        show_axes : bool
            Tampilkan sumbu koordinat
        """
        self.window_size = window_size
        self.background_color = background_color
        self.show_axes = show_axes
        
        # Initialize plotter
        self.plotter = pv.Plotter(window_size=window_size)
        self.plotter.set_background(background_color)
        
        if show_axes:
            self.plotter.show_axes()
        
        # Store actors for updates
        self.pump_actor = None
        self.text_actors = {}
        self.pressure_actor = None
        
        print(f"[Visualizer] Initialized with window size {window_size}")
    
    def load_step_file(self, step_file: str) -> Optional[pv.PolyData]:
        """
        Memuat file STEP dan mengkonversi ke mesh PyVista.
        
        Parameters:
        -----------
        step_file : str
            Path file STEP
            
        Returns:
        --------
        mesh : pv.PolyData or None
            Mesh 3D atau None jika gagal
        """
        try:
            print(f"[Visualizer] Loading STEP file: {step_file}")
            
            # Check if file exists
            if not os.path.exists(step_file):
                print(f"[Visualizer] STEP file not found: {step_file}")
                return None
            
            # Try to load using PyVista's reader
            # Note: PyVista may need additional dependencies for STEP
            # Fallback to creating synthetic geometry if needed
            
            reader = pv.get_reader(step_file)
            mesh = reader.read()
            
            print(f"[Visualizer] Loaded mesh with {mesh.n_points} points, {mesh.n_cells} cells")
            return mesh
            
        except Exception as e:
            print(f"[Visualizer] Error loading STEP: {str(e)}")
            print(f"[Visualizer] Will create synthetic pump geometry")
            return None
    
    def create_synthetic_pump(self) -> pv.PolyData:
        """
        Membuat geometri pompa sintetis jika STEP tidak tersedia.
        
        Returns:
        --------
        pump_mesh : pv.PolyData
            Mesh pompa sintetis
        """
        print("[Visualizer] Creating synthetic pump geometry...")
        
        # Create main components as separate meshes
        meshes = []
        
        # 1. Casing (volute) - approximated as a cylinder with modifications
        casing = pv.Cylinder(
            center=(0, 0, 0),
            direction=(0, 0, 1),
            radius=0.12,  # 120mm
            height=0.15    # 150mm
        )
        meshes.append(casing)
        
        # 2. Impeller - smaller cylinder inside
        impeller = pv.Cylinder(
            center=(0, 0, 0),
            direction=(0, 0, 1),
            radius=0.10,  # 100mm
            height=0.08   # 80mm
        )
        meshes.append(impeller)
        
        # 3. Suction flange
        suction = pv.Cylinder(
            center=(0, 0, -0.12),
            direction=(0, 0, 1),
            radius=0.045,  # 45mm (90mm diameter)
            height=0.08
        )
        meshes.append(suction)
        
        # 4. Discharge flange (at angle)
        discharge = pv.Cylinder(
            center=(0.08, 0.08, 0),
            direction=(1, 1, 0),
            radius=0.03,   # 30mm (60mm diameter)
            height=0.08
        )
        meshes.append(discharge)
        
        # 5. DE Bearing (Drive End)
        bearing_de = pv.Cylinder(
            center=(0, 0, 0.12),
            direction=(0, 0, 1),
            radius=0.05,   # 50mm (100mm diameter)
            height=0.03    # 30mm width
        )
        meshes.append(bearing_de)
        
        # 6. NDE Bearing (Non-Drive End)
        bearing_nde = pv.Cylinder(
            center=(0, 0, -0.18),
            direction=(0, 0, 1),
            radius=0.05,
            height=0.03
        )
        meshes.append(bearing_nde)
        
        # 7. Shaft
        shaft = pv.Cylinder(
            center=(0, 0, -0.15),
            direction=(0, 0, 1),
            radius=0.02,   # 20mm (40mm diameter)
            height=0.40    # 400mm length
        )
        meshes.append(shaft)
        
        # 8. Mechanical Seal
        seal = pv.Cylinder(
            center=(0, 0, 0.08),
            direction=(0, 0, 1),
            radius=0.055,
            height=0.015
        )
        meshes.append(seal)
        
        # Merge all meshes
        pump_mesh = meshes[0]
        for mesh in meshes[1:]:
            pump_mesh = pump_mesh.merge(mesh)
        
        print(f"[Visualizer] Created synthetic pump with {pump_mesh.n_points} points")
        
        return pump_mesh
    
    def color_by_condition(self,
                          mesh: pv.PolyData,
                          condition: str,
                          risk_level: str = 'Low') -> pv.PolyData:
        """
        Mewarnai mesh berdasarkan kondisi dan risk level.
        
        Parameters:
        -----------
        mesh : pv.PolyData
            Mesh pompa
        condition : str
            Kondisi pompa
        risk_level : str
            Tingkat risiko
            
        Returns:
        --------
        colored_mesh : pv.PolyData
            Mesh dengan warna
        """
        # Get color based on condition
        base_color = self.CONDITION_COLORS.get(condition, self.CONDITION_COLORS['unknown'])
        risk_color = self.RISK_COLORS.get(risk_level, '#808080')
        
        # Blend colors based on risk
        # For simplicity, use condition color for main body, risk color for highlights
        
        # Add scalars for coloring
        # Create a simple scalar field based on z-coordinate
        z_coords = mesh.points[:, 2]
        scalars = (z_coords - z_coords.min()) / (z_coords.max() - z_coords.min())
        
        mesh['scalars'] = scalars
        
        return mesh
    
    def add_pressure_contour(self,
                            pressure_file: str,
                            opacity: float = 0.5) -> Optional[pv.PolyData]:
        """
        Menambahkan kontur tekanan dari file VTK.
        
        Parameters:
        -----------
        pressure_file : str
            Path file VTK dengan data tekanan
        opacity : float
            Opacity kontur (0-1)
            
        Returns:
        --------
        contour : pv.PolyData or None
            Mesh kontur tekanan
        """
        try:
            if not os.path.exists(pressure_file):
                print(f"[Visualizer] Pressure file not found: {pressure_file}")
                return None
            
            print(f"[Visualizer] Loading pressure data: {pressure_file}")
            
            # Load pressure field
            pressure_grid = pv.read(pressure_file)
            
            # Create contour slices
            contour = pressure_grid.contour()
            
            # Add to plotter with transparency
            self.pressure_actor = self.plotter.add_mesh(
                contour,
                scalars='pressure',
                cmap='coolwarm',
                opacity=opacity,
                show_scalar_bar=True,
                scalar_bar_args={'title': 'Pressure (Pa)'}
            )
            
            print(f"[Visualizer] Pressure contour added")
            return contour
            
        except Exception as e:
            print(f"[Visualizer] Error adding pressure contour: {str(e)}")
            return None
    
    def add_info_overlay(self,
                        probabilities: Dict[str, float],
                        rpn: int,
                        risk_level: str,
                        recommendation: str,
                        vibration_rms: float):
        """
        Menambahkan overlay informasi teks.
        
        Parameters:
        -----------
        probabilities : dict
            Probabilitas untuk setiap kondisi
        rpn : int
            Risk Priority Number
        risk_level : str
            Tingkat risiko
        recommendation : str
            Rekomendasi tindakan
        vibration_rms : float
            Nilai getaran RMS
        """
        # Title
        self.plotter.add_text(
            "Digital Twin - Pump CP02-241-P9011B",
            position='upper_edge',
            font_size=16,
            color='white',
            font='arial'
        )
        
        # Main status box (top left)
        status_text = f"""CONDITION MONITORING
━━━━━━━━━━━━━━━━━━━━━
Vibration RMS: {vibration_rms:.2f} mm/s
RPN: {rpn} | Risk: {risk_level}
━━━━━━━━━━━━━━━━━━━━━"""
        
        self.plotter.add_text(
            status_text,
            position=(10, 600),
            font_size=12,
            color='white',
            font='courier'
        )
        
        # Probabilities box (top right)
        prob_text = "PROBABILITIES\n━━━━━━━━━━━━━━━━━━━━━\n"
        for condition, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 10) + "░" * (10 - int(prob * 10))
            prob_text += f"{condition:15s}: {prob:.2f} {bar}\n"
        prob_text += "━━━━━━━━━━━━━━━━━━━━━"
        
        self.plotter.add_text(
            prob_text,
            position=(800, 500),
            font_size=11,
            color='white',
            font='courier'
        )
        
        # Recommendation box (bottom)
        rec_color = self.RISK_COLORS.get(risk_level, 'white')
        self.plotter.add_text(
            f"RECOMMENDATION: {recommendation}",
            position='lower_edge',
            font_size=14,
            color=rec_color,
            font='arial'
        )
        
        # Legend
        legend_text = """LEGEND
🟢 Normal  🟡 Pre-Seal  🟠 Pre-Bearing  🔴 Pre-Hydraulic"""
        
        self.plotter.add_text(
            legend_text,
            position=(10, 50),
            font_size=10,
            color='white',
            font='courier'
        )
    
    def visualize_pump(self,
                      step_file: Optional[str] = None,
                      condition: str = 'normal',
                      probabilities: Optional[Dict[str, float]] = None,
                      rpn: int = 50,
                      risk_level: str = 'Low',
                      recommendation: str = 'Continue normal monitoring',
                      vibration_rms: float = 2.5,
                      pressure_file: Optional[str] = None,
                      screenshot_file: Optional[str] = "output/screenshot.png",
                      interactive: bool = True):
        """
        Fungsi utama untuk visualisasi pompa.
        
        Parameters:
        -----------
        step_file : str, optional
            Path file STEP (jika None, gunakan sintetis)
        condition : str
            Kondisi pompa saat ini
        probabilities : dict
            Probabilitas dari model LSTM
        rpn : int
            Risk Priority Number
        risk_level : str
            Tingkat risiko
        recommendation : str
            Rekomendasi tindakan
        vibration_rms : float
            Nilai getaran RMS
        pressure_file : str, optional
            Path file VTK tekanan
        screenshot_file : str, optional
            Path untuk menyimpan screenshot
        interactive : bool
            Tampilkan jendela interaktif
        """
        print("=" * 60)
        print("3D VISUALIZATION")
        print("=" * 60)
        
        # Default probabilities if not provided
        if probabilities is None:
            probabilities = {
                'normal': 0.7,
                'pre_bearing': 0.1,
                'pre_seal': 0.1,
                'pre_hydraulic': 0.1
            }
        
        # Load or create pump mesh
        pump_mesh = None
        if step_file and os.path.exists(step_file):
            pump_mesh = self.load_step_file(step_file)
        
        if pump_mesh is None:
            pump_mesh = self.create_synthetic_pump()
        
        # Color mesh by condition
        colored_mesh = self.color_by_condition(pump_mesh, condition, risk_level)
        
        # Add pump mesh to plotter
        self.pump_actor = self.plotter.add_mesh(
            colored_mesh,
            color=self.CONDITION_COLORS.get(condition, 'gray'),
            opacity=0.9,
            show_edges=True,
            edge_color='black',
            line_width=0.5
        )
        
        # Add pressure contour if available
        if pressure_file:
            self.add_pressure_contour(pressure_file)
        
        # Add info overlay
        self.add_info_overlay(
            probabilities=probabilities,
            rpn=rpn,
            risk_level=risk_level,
            recommendation=recommendation,
            vibration_rms=vibration_rms
        )
        
        # Set camera position
        self.plotter.camera_position = [
            (0.5, 0.5, 0.3),   # Camera location
            (0, 0, 0),          # Focal point
            (0, 0, 1)           # Up direction
        ]
        
        # Add scalar bar for reference
        self.plotter.add_scalar_bar(
            title='Component',
            n_labels=0,
            italic=True,
            bold=True,
            title_font_size=12,
            label_font_size=10,
            position_x=0.85,
            position_y=0.05
        )
        
        # Save screenshot if requested
        if screenshot_file:
            os.makedirs(os.path.dirname(screenshot_file), exist_ok=True)
            self.plotter.screenshot(screenshot_file)
            print(f"[Visualizer] Screenshot saved: {screenshot_file}")
        
        # Show interactive window
        if interactive:
            print("[Visualizer] Launching interactive window...")
            print("[Visualizer] Controls: Left-click rotate, Right-click zoom, Scroll pan")
            self.plotter.show()
        
        print("=" * 60)
    
    def update_visualization(self,
                            condition: str,
                            probabilities: Dict[str, float],
                            rpn: int,
                            risk_level: str,
                            recommendation: str,
                            vibration_rms: float):
        """
        Update visualisasi dengan data baru (untuk real-time).
        
        Parameters:
        -----------
        condition : str
            Kondisi baru
        probabilities : dict
            Probabilitas baru
        rpn : int
            RPN baru
        risk_level : str
            Risk level baru
        recommendation : str
            Rekomendasi baru
        vibration_rms : float
            Getaran RMS baru
        """
        # Clear previous text actors
        for actor in self.text_actors.values():
            self.plotter.remove_actor(actor)
        
        # Update pump color
        if self.pump_actor:
            # Remove and re-add with new color
            self.plotter.remove_actor(self.pump_actor)
            # Note: In practice, you'd want to keep the mesh and just update color
            # This is simplified for demonstration
        
        # Re-add info overlay
        self.add_info_overlay(
            probabilities=probabilities,
            rpn=rpn,
            risk_level=risk_level,
            recommendation=recommendation,
            vibration_rms=vibration_rms
        )
        
        self.plotter.render()
    
    def close(self):
        """Menutup plotter."""
        self.plotter.close()
        print("[Visualizer] Plotter closed")


def visualize_pump_condition(probabilities: Dict[str, float],
                              rpn: int,
                              risk_level: str,
                              recommendation: str,
                              vibration_rms: float,
                              condition: str = 'normal',
                              step_file: str = "output/pump_assembly.stp",
                              pressure_file: str = "output/pressure.vtk",
                              screenshot_file: str = "output/screenshot.png",
                              interactive: bool = True):
    """
    Fungsi helper untuk visualisasi kondisi pompa.
    
    Parameters:
    -----------
    probabilities : dict
        Probabilitas dari model LSTM
    rpn : int
        Risk Priority Number
    risk_level : str
        Tingkat risiko
    recommendation : str
        Rekomendasi tindakan
    vibration_rms : float
        Nilai getaran RMS
    condition : str
        Kondisi pompa
    step_file : str
        Path file STEP
    pressure_file : str
        Path file VTK tekanan
    screenshot_file : str
        Path screenshot
    interactive : bool
        Tampilkan jendela interaktif
    """
    visualizer = PumpVisualizer()
    
    visualizer.visualize_pump(
        step_file=step_file,
        condition=condition,
        probabilities=probabilities,
        rpn=rpn,
        risk_level=risk_level,
        recommendation=recommendation,
        vibration_rms=vibration_rms,
        pressure_file=pressure_file,
        screenshot_file=screenshot_file,
        interactive=interactive
    )
    
    return visualizer


def main_visualization_demo():
    """
    Demo visualisasi dengan data contoh.
    """
    print("=" * 60)
    print("PUMP VISUALIZATION DEMO")
    print("=" * 60)
    
    # Example data - Pre-bearing condition with high risk
    example_data = {
        'probabilities': {
            'normal': 0.10,
            'pre_bearing': 0.75,
            'pre_seal': 0.10,
            'pre_hydraulic': 0.05
        },
        'rpn': 280,
        'risk_level': 'High',
        'recommendation': 'Plan bearing replacement within 1 week',
        'vibration_rms': 8.5,
        'condition': 'pre_bearing'
    }
    
    # Create visualizer
    visualizer = visualize_pump_condition(
        probabilities=example_data['probabilities'],
        rpn=example_data['rpn'],
        risk_level=example_data['risk_level'],
        recommendation=example_data['recommendation'],
        vibration_rms=example_data['vibration_rms'],
        condition=example_data['condition'],
        step_file="output/pump_assembly.stp",
        pressure_file="output/pressure.vtk",
        screenshot_file="output/screenshot.png",
        interactive=True
    )
    
    print("\\nVisualization demo completed!")


if __name__ == "__main__":
    main_visualization_demo()
