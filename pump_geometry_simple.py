"""
pump_geometry_simple.py
=======================
Versi sederhana tanpa pythonOCC - menggunakan PyVista untuk geometri.
"""

import os
import numpy as np
import pyvista as pv


def build_pump_assembly_simple(output_file: str = "output/pump_assembly.stp"):
    """
    Membuat geometri pompa sederhana menggunakan PyVista.
    Tidak memerlukan pythonOCC.
    """
    print("[PumpGeometry] Creating simplified pump geometry with PyVista...")
    
    # Create output directory
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Create pump components as VTK meshes
    meshes = []
    
    # 1. Casing (volute) - main cylindrical body
    casing = pv.Cylinder(
        center=(0, 0, 0),
        direction=(0, 0, 1),
        radius=0.12,  # 120mm
        height=0.15   # 150mm
    )
    meshes.append(('casing', casing))
    
    # 2. Impeller - smaller cylinder inside
    impeller = pv.Cylinder(
        center=(0, 0, 0),
        direction=(0, 0, 1),
        radius=0.10,  # 100mm
        height=0.08   # 80mm
    )
    meshes.append(('impeller', impeller))
    
    # 3. Suction flange
    suction = pv.Cylinder(
        center=(0, 0, -0.12),
        direction=(0, 0, 1),
        radius=0.045,  # 45mm
        height=0.08
    )
    meshes.append(('suction', suction))
    
    # 4. Discharge flange (at 45 degree angle)
    discharge = pv.Cylinder(
        center=(0.08, 0.08, 0),
        direction=(1, 1, 0),
        radius=0.03,   # 30mm
        height=0.08
    )
    meshes.append(('discharge', discharge))
    
    # 5. DE Bearing
    bearing_de = pv.Cylinder(
        center=(0, 0, 0.12),
        direction=(0, 0, 1),
        radius=0.05,
        height=0.03
    )
    meshes.append(('bearing_de', bearing_de))
    
    # 6. NDE Bearing
    bearing_nde = pv.Cylinder(
        center=(0, 0, -0.18),
        direction=(0, 0, 1),
        radius=0.05,
        height=0.03
    )
    meshes.append(('bearing_nde', bearing_nde))
    
    # 7. Shaft
    shaft = pv.Cylinder(
        center=(0, 0, -0.15),
        direction=(0, 0, 1),
        radius=0.02,
        height=0.40
    )
    meshes.append(('shaft', shaft))
    
    # 8. Mechanical Seal
    seal = pv.Cylinder(
        center=(0, 0, 0.08),
        direction=(0, 0, 1),
        radius=0.055,
        height=0.015
    )
    meshes.append(('seal', seal))
    
    # Merge all meshes
    pump_mesh = meshes[0][1]
    for name, mesh in meshes[1:]:
        pump_mesh = pump_mesh.merge(mesh)
    
    # Save as VTK (since we don't have STEP support without pythonOCC)
    vtk_file = output_file.replace('.stp', '.vtk')
    pump_mesh.save(vtk_file)
    print(f"[PumpGeometry] Saved to: {vtk_file}")
    
    # Also save as STL for compatibility
    stl_file = output_file.replace('.stp', '.stl')
    pump_mesh.save(stl_file)
    print(f"[PumpGeometry] Saved to: {stl_file}")
    
    print(f"[PumpGeometry] Created pump with {pump_mesh.n_points} points, {pump_mesh.n_cells} cells")
    
    return pump_mesh


# Replace the import in main.py to use this if pythonOCC not available
if __name__ == "__main__":
    build_pump_assembly_simple()
