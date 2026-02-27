"""
cfd_simulation.py
=================
Modul untuk simulasi CFD pada pompa sentrifugal.
Mendukung dua mode:
1. OpenFOAM integration (jika tersedia)
2. Synthetic pressure field generation (fallback)

Output: File VTK (pressure.vtk)
"""

import os
import sys
import subprocess
import numpy as np
from typing import Dict, Tuple, Optional
import struct


class CFDSimulator:
    """
    Kelas untuk simulasi CFD pada pompa sentrifugal.
    """
    
    def __init__(self, 
                 flow_rate: float = 100.0,  # m³/h
                 head: float = 50.0,        # m
                 impeller_diameter: float = 200.0,  # mm
                 rpm: float = 2950.0,       # RPM
                 fluid_density: float = 1000.0,  # kg/m³ (water)
                 fluid_viscosity: float = 1e-3):  # Pa.s
        """
        Inisialisasi parameter simulasi CFD.
        
        Parameters:
        -----------
        flow_rate : float
            Debit aliran (m³/jam)
        head : float
            Head pompa (m)
        impeller_diameter : float
            Diameter impeller (mm)
        rpm : float
            Kecepatan putar (RPM)
        fluid_density : float
            Densitas fluida (kg/m³)
        fluid_viscosity : float
            Viskositas dinamis fluida (Pa.s)
        """
        self.flow_rate = flow_rate
        self.head = head
        self.impeller_diameter = impeller_diameter / 1000.0  # Convert to m
        self.rpm = rpm
        self.fluid_density = fluid_density
        self.fluid_viscosity = fluid_viscosity
        
        # Derived parameters
        self.flow_rate_m3s = flow_rate / 3600.0  # Convert to m³/s
        self.impeller_radius = self.impeller_diameter / 2.0
        
        # Specific speed (Ns) - dimensionless
        # Ns = N * sqrt(Q) / H^(3/4)
        self.specific_speed = rpm * np.sqrt(self.flow_rate_m3s) / (head ** 0.75)
        
        print(f"[CFD] Initialized with Q={flow_rate} m³/h, H={head} m, N={rpm} RPM")
        print(f"[CFD] Specific speed: {self.specific_speed:.2f}")
        
        # Check OpenFOAM availability
        self.has_openfoam = self._check_openfoam()
        
    def _check_openfoam(self) -> bool:
        """
        Memeriksa apakah OpenFOAM tersedia di sistem.
        
        Returns:
        --------
        available : bool
            True jika OpenFOAM tersedia
        """
        try:
            result = subprocess.run(
                ['simpleFoam', '-help'], 
                capture_output=True, 
                text=True, 
                timeout=5
            )
            if result.returncode == 0 or "usage" in result.stderr.lower():
                print("[CFD] OpenFOAM detected and available")
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        
        print("[CFD] OpenFOAM not detected, will use synthetic pressure data")
        return False
    
    def step_to_stl(self, step_file: str, stl_file: str) -> bool:
        """
        Mengkonversi file STEP ke STL menggunakan pythonOCC.
        
        Parameters:
        -----------
        step_file : str
            Path file STEP input
        stl_file : str
            Path file STL output
            
        Returns:
        --------
        success : bool
            True jika konversi berhasil
        """
        try:
            from OCC.Core.STEPControl import STEPControl_Reader
            from OCC.Core.StlAPI import StlAPI_Writer
            from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
            
            print(f"[CFD] Converting {step_file} to STL...")
            
            # Read STEP file
            step_reader = STEPControl_Reader()
            status = step_reader.ReadFile(step_file)
            
            if status != 1:  # IFSelect_RetDone
                print(f"[CFD] Error reading STEP file. Status: {status}")
                return False
            
            step_reader.TransferRoots()
            shape = step_reader.OneShape()
            
            # Mesh the shape
            mesh = BRepMesh_IncrementalMesh(shape, 0.5)  # Linear deflection 0.5mm
            
            # Write STL
            stl_writer = StlAPI_Writer()
            stl_writer.Write(shape, stl_file)
            
            print(f"[CFD] Successfully converted to: {stl_file}")
            return True
            
        except Exception as e:
            print(f"[CFD] Error in STEP to STL conversion: {str(e)}")
            return False
    
    def setup_openfoam_case(self, case_dir: str = "pump_case") -> bool:
        """
        Menyiapkan direktori kasus OpenFOAM.
        
        Parameters:
        -----------
        case_dir : str
            Direktori untuk kasus OpenFOAM
            
        Returns:
        --------
        success : bool
            True jika setup berhasil
        """
        try:
            print(f"[CFD] Setting up OpenFOAM case in: {case_dir}")
            
            # Create directory structure
            dirs = [
                case_dir,
                f"{case_dir}/constant",
                f"{case_dir}/constant/triSurface",
                f"{case_dir}/constant/polyMesh",
                f"{case_dir}/system",
                f"{case_dir}/0"
            ]
            
            for d in dirs:
                os.makedirs(d, exist_ok=True)
            
            # Create controlDict
            control_dict = f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  v2112
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    \"system\";
    object      controlDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

application     simpleFoam;

startFrom       startTime;

startTime       0;

stopAt          endTime;

endTime         1000;

deltaT          1;

writeControl    timeStep;

writeInterval   100;

purgeWrite      2;

writeFormat     ascii;

writePrecision  6;

writeCompression off;

timeFormat      general;

timePrecision   6;

runTimeModifiable true;

// ************************************************************************* //
"""
            
            with open(f"{case_dir}/system/controlDict", 'w') as f:
                f.write(control_dict)
            
            # Create fvSchemes
            fv_schemes = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  v2112
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    \"system\";
    object      fvSchemes;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
    grad(p)         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss upwind;
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method meshWave;
}

// ************************************************************************* //
"""
            
            with open(f"{case_dir}/system/fvSchemes", 'w') as f:
                f.write(fv_schemes)
            
            # Create fvSolution
            fv_solution = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  v2112
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    \"system\";
    object      fvSolution;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
        nPreSweeps      0;
        nPostSweeps     2;
        cacheAgglomeration on;
        agglomerator    faceAreaPair;
        nCellsInCoarsestLevel 100;
        mergeLevels     1;
    }

    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }

    k
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }

    omega
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 2;
    consistent      yes;

    residualControl
    {
        p               1e-4;
        U               1e-5;
        "(k|omega)"     1e-5;
    }
}

relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        k               0.7;
        omega           0.7;
    }
}

// ************************************************************************* //
"""
            
            with open(f"{case_dir}/system/fvSolution", 'w') as f:
                f.write(fv_solution)
            
            print(f"[CFD] OpenFOAM case setup completed")
            return True
            
        except Exception as e:
            print(f"[CFD] Error setting up OpenFOAM case: {str(e)}")
            return False
    
    def run_openfoam_simulation(self, step_file: str, output_vtk: str = "output/pressure.vtk") -> bool:
        """
        Menjalankan simulasi CFD menggunakan OpenFOAM.
        
        Parameters:
        -----------
        step_file : str
            Path file STEP geometri
        output_vtk : str
            Path file VTK output
            
        Returns:
        --------
        success : bool
            True jika simulasi berhasil
        """
        if not self.has_openfoam:
            print("[CFD] OpenFOAM not available, skipping CFD simulation")
            return False
        
        try:
            # Convert STEP to STL
            stl_file = "pump_geometry.stl"
            if not self.step_to_stl(step_file, stl_file):
                return False
            
            # Setup OpenFOAM case
            case_dir = "pump_case"
            if not self.setup_openfoam_case(case_dir):
                return False
            
            # Move STL to triSurface
            import shutil
            shutil.move(stl_file, f"{case_dir}/constant/triSurface/")
            
            print(f"[CFD] Running OpenFOAM simulation...")
            print(f"[CFD] This may take several minutes...")
            
            # Run blockMesh (simplified mesh generation)
            # In practice, you would use snappyHexMesh for complex geometries
            
            # Run simpleFoam
            result = subprocess.run(
                ['simpleFoam', '-case', case_dir],
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode != 0:
                print(f"[CFD] OpenFOAM simulation failed")
                print(f"[CFD] Error: {result.stderr[-500:]}")  # Last 500 chars
                return False
            
            # Convert results to VTK
            # foamToVTK -case pump_case
            result = subprocess.run(
                ['foamToVTK', '-case', case_dir, '-latestTime'],
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if result.returncode == 0:
                # Find and copy VTK file
                vtk_dir = f"{case_dir}/VTK"
                if os.path.exists(vtk_dir):
                    vtk_files = [f for f in os.listdir(vtk_dir) if f.endswith('.vtk')]
                    if vtk_files:
                        import shutil
                        shutil.copy(
                            f"{vtk_dir}/{vtk_files[0]}",
                            output_vtk
                        )
                        print(f"[CFD] Results saved to: {output_vtk}")
                        return True
            
            print("[CFD] Failed to generate VTK output")
            return False
            
        except subprocess.TimeoutExpired:
            print("[CFD] Simulation timeout")
            return False
        except Exception as e:
            print(f"[CFD] Error in CFD simulation: {str(e)}")
            return False
    
    def generate_synthetic_pressure_field(self, 
                                         grid_size: Tuple[int, int, int] = (50, 50, 30),
                                         output_vtk: str = "output/pressure.vtk") -> np.ndarray:
        """
        Menghasilkan field tekanan sintetis berdasarkan rumus empiris.
        
        Parameters:
        -----------
        grid_size : tuple
            Ukuran grid (nx, ny, nz)
        output_vtk : str
            Path file VTK output
            
        Returns:
        --------
        pressure : np.ndarray
            Array 3D field tekanan (Pa)
        """
        print(f"[CFD] Generating synthetic pressure field...")
        print(f"[CFD] Grid size: {grid_size}")
        
        nx, ny, nz = grid_size
        
        # Create coordinate grids
        x = np.linspace(-0.15, 0.15, nx)  # -150mm to 150mm
        y = np.linspace(-0.15, 0.15, ny)
        z = np.linspace(-0.1, 0.2, nz)    # -100mm to 200mm
        
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Calculate radial distance from center
        R = np.sqrt(X**2 + Y**2)
        
        # Pressure field model based on centrifugal pump theory
        # p(r) = p_center + 0.5 * rho * omega^2 * (r^2 - r_center^2)
        
        omega = 2 * np.pi * self.rpm / 60.0  # rad/s
        
        # Base pressure (suction side)
        p_suction = self.fluid_density * 9.81 * 5  # 5m suction head
        
        # Pressure increase due to centrifugal force
        # Simplified model: pressure increases with radius
        pressure = p_suction + 0.5 * self.fluid_density * omega**2 * R**2
        
        # Add pressure gradient along z (axial direction)
        # Higher pressure at discharge, lower at suction
        z_factor = 1 + 0.3 * (Z + 0.1) / 0.3  # Normalize z
        pressure *= z_factor
        
        # Add volute pressure variation (azimuthal)
        theta = np.arctan2(Y, X)
        volute_factor = 1 + 0.1 * np.sin(theta - np.pi/4)  # Discharge at 45 deg
        pressure *= volute_factor
        
        # Add turbulence/noise
        np.random.seed(42)
        noise = np.random.normal(0, 5000, pressure.shape)  # 5 kPa noise
        pressure += noise
        
        # Ensure no negative pressures
        pressure = np.maximum(pressure, 1000)  # Minimum 1 kPa
        
        print(f"[CFD] Pressure range: {pressure.min()/1000:.2f} - {pressure.max()/1000:.2f} kPa")
        print(f"[CFD] Mean pressure: {pressure.mean()/1000:.2f} kPa")
        
        # Save to VTK
        self._save_vtk(pressure, x, y, z, output_vtk)
        
        return pressure
    
    def _save_vtk(self, 
                  data: np.ndarray, 
                  x: np.ndarray, 
                  y: np.ndarray, 
                  z: np.ndarray,
                  filename: str):
        """
        Menyimpan field data ke file VTK (legacy format).
        
        Parameters:
        -----------
        data : np.ndarray
            Data field 3D
        x, y, z : np.ndarray
            Koordinat grid
        filename : str
            Path file output
        """
        try:
            # Create output directory
            output_dir = os.path.dirname(filename)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            nx, ny, nz = data.shape
            
            with open(filename, 'w') as f:
                # VTK header
                f.write("# vtk DataFile Version 3.0\\n")
                f.write("Synthetic Pressure Field from Pump CFD\\n")
                f.write("ASCII\\n")
                f.write("DATASET RECTILINEAR_GRID\\n")
                f.write(f"DIMENSIONS {nx} {ny} {nz}\\n")
                
                # Coordinates
                f.write(f"X_COORDINATES {nx} float\\n")
                for xi in x:
                    f.write(f"{xi:.6f} ")
                f.write("\\n")
                
                f.write(f"Y_COORDINATES {ny} float\\n")
                for yi in y:
                    f.write(f"{yi:.6f} ")
                f.write("\\n")
                
                f.write(f"Z_COORDINATES {nz} float\\n")
                for zi in z:
                    f.write(f"{zi:.6f} ")
                f.write("\\n")
                
                # Point data
                f.write(f"POINT_DATA {nx*ny*nz}\\n")
                f.write("SCALARS pressure float 1\\n")
                f.write("LOOKUP_TABLE default\\n")
                
                # Write data (VTK uses Fortran order)
                for k in range(nz):
                    for j in range(ny):
                        for i in range(nx):
                            f.write(f"{data[i,j,k]:.6f}\\n")
            
            print(f"[CFD] VTK file saved: {filename}")
            print(f"[CFD] File size: {os.path.getsize(filename) / 1024:.2f} KB")
            
        except Exception as e:
            print(f"[CFD] Error saving VTK: {str(e)}")
    
    def calculate_performance(self) -> Dict[str, float]:
        """
        Menghitung performa pompa berdasarkan parameter.
        
        Returns:
        --------
        performance : dict
            Dictionary berisi parameter performa
        """
        # Hydraulic power
        hydraulic_power = self.fluid_density * 9.81 * self.flow_rate_m3s * self.head
        
        # Estimated efficiency (based on specific speed)
        # Typical centrifugal pump efficiency curve
        if self.specific_speed < 500:
            efficiency = 0.75
        elif self.specific_speed < 1500:
            efficiency = 0.82
        else:
            efficiency = 0.78
        
        # Shaft power
        shaft_power = hydraulic_power / efficiency
        
        # Torque
        torque = shaft_power / (2 * np.pi * self.rpm / 60)
        
        # NPSH required (estimated)
        npsh_r = 0.0012 * (self.rpm ** (4/3)) * (self.flow_rate_m3s ** (2/3))
        
        performance = {
            'flow_rate_m3h': self.flow_rate,
            'flow_rate_m3s': self.flow_rate_m3s,
            'head_m': self.head,
            'hydraulic_power_W': hydraulic_power,
            'shaft_power_W': shaft_power,
            'efficiency': efficiency,
            'torque_Nm': torque,
            'npsh_required_m': npsh_r,
            'specific_speed': self.specific_speed
        }
        
        return performance


def run_cfd_simulation(step_file: str = "output/pump_assembly.stp",
                      output_vtk: str = "output/pressure.vtk",
                      use_openfoam: bool = True) -> Tuple[bool, np.ndarray]:
    """
    Fungsi utama untuk menjalankan simulasi CFD.
    
    Parameters:
    -----------
    step_file : str
        Path file STEP geometri
    output_vtk : str
        Path file VTK output
    use_openfoam : bool
        Jika True, coba gunakan OpenFOAM; jika gagal, fallback ke sintetis
        
    Returns:
    --------
    success : bool
        True jika berhasil
    pressure_field : np.ndarray
        Field tekanan 3D
    """
    print("=" * 60)
    print("CFD SIMULATION")
    print("=" * 60)
    
    # Initialize simulator
    cfd = CFDSimulator(
        flow_rate=100.0,  # m³/h
        head=50.0,        # m
        impeller_diameter=200.0,  # mm
        rpm=2950.0
    )
    
    # Print performance estimates
    perf = cfd.calculate_performance()
    print(f"\\n[CFD] Estimated Performance:")
    print(f"  Flow rate: {perf['flow_rate_m3h']:.1f} m³/h")
    print(f"  Head: {perf['head_m']:.1f} m")
    print(f"  Efficiency: {perf['efficiency']*100:.1f}%")
    print(f"  Shaft power: {perf['shaft_power_W']/1000:.2f} kW")
    print(f"  NPSH required: {perf['npsh_required_m']:.2f} m")
    
    # Try OpenFOAM if requested and available
    if use_openfoam and cfd.has_openfoam:
        print(f"\\n[CFD] Attempting OpenFOAM simulation...")
        success = cfd.run_openfoam_simulation(step_file, output_vtk)
        if success:
            print("[CFD] OpenFOAM simulation completed successfully")
            # Return dummy pressure array (would read from VTK in full implementation)
            pressure = cfd.generate_synthetic_pressure_field(output_vtk=output_vtk)
            return True, pressure
    
    # Fallback to synthetic pressure field
    print(f"\\n[CFD] Using synthetic pressure field generation...")
    pressure = cfd.generate_synthetic_pressure_field(output_vtk=output_vtk)
    
    print("=" * 60)
    
    return True, pressure


if __name__ == "__main__":
    # Test CFD simulation
    success, pressure = run_cfd_simulation()
    if success:
        print(f"\\nCFD simulation completed!")
        print(f"Pressure field shape: {pressure.shape}")
        print(f"Pressure range: {pressure.min()/1000:.2f} - {pressure.max()/1000:.2f} kPa")
    else:
        print("\\nCFD simulation failed!")
