"""
pump_geometry.py
================
Modul untuk membuat model 3D parametrik pompa sentrifugal menggunakan pythonOCC.
Komponen: Casing volute, impeller 6 sudu, bearing (DE/NDE), mechanical seal.

Output: File STEP (pump_assembly.stp)
"""

import os
import math
from typing import Tuple, List

# pythonOCC imports
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir, gp_Vec, gp_Trsf, gp_Ax1
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeCylinder, 
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeTorus
)
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Transform
)
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepTools import BRepTools_WireExplorer
from OCC.Core.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCC.Core.GCE2d import GCE2d_MakeSegment
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakePipe
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.Interface import Interface_Static
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound


class PumpGeometry:
    """
    Kelas untuk membuat geometri 3D pompa sentrifugal.
    """
    
    def __init__(self, 
                 impeller_diameter: float = 200.0,
                 impeller_blades: int = 6,
                 impeller_hub_diameter: float = 50.0,
                 suction_diameter: float = 80.0,
                 discharge_diameter: float = 50.0,
                 bearing_inner_dia: float = 40.0,
                 bearing_outer_dia: float = 80.0,
                 bearing_width: float = 20.0,
                 shaft_diameter: float = 40.0):
        """
        Inisialisasi parameter geometri pompa.
        
        Parameters:
        -----------
        impeller_diameter : float
            Diameter impeller dalam mm (default: 200)
        impeller_blades : int
            Jumlah sudu impeller (default: 6)
        impeller_hub_diameter : float
            Diameter hub impeller dalam mm (default: 50)
        suction_diameter : float
            Diameter pipa hisap dalam mm (default: 80)
        discharge_diameter : float
            Diameter pipa discharge dalam mm (default: 50)
        bearing_inner_dia : float
            Diameter dalam bearing dalam mm (default: 40)
        bearing_outer_dia : float
            Diameter luar bearing dalam mm (default: 80)
        bearing_width : float
            Lebar bearing dalam mm (default: 20)
        shaft_diameter : float
            Diameter poros dalam mm (default: 40)
        """
        self.impeller_diameter = impeller_diameter
        self.impeller_blades = impeller_blades
        self.impeller_hub_diameter = impeller_hub_diameter
        self.impeller_radius = impeller_diameter / 2.0
        self.hub_radius = impeller_hub_diameter / 2.0
        
        self.suction_diameter = suction_diameter
        self.discharge_diameter = discharge_diameter
        self.suction_radius = suction_diameter / 2.0
        self.discharge_radius = discharge_diameter / 2.0
        
        self.bearing_inner_dia = bearing_inner_dia
        self.bearing_outer_dia = bearing_outer_dia
        self.bearing_width = bearing_width
        self.bearing_inner_radius = bearing_inner_dia / 2.0
        self.bearing_outer_radius = bearing_outer_dia / 2.0
        
        self.shaft_diameter = shaft_diameter
        self.shaft_radius = shaft_diameter / 2.0
        
        # Dimensi casing (dihitung dari dimensi impeller)
        self.casing_thickness = 15.0  # mm
        self.casing_length = impeller_diameter * 1.5
        self.casing_width = impeller_diameter * 1.3
        self.casing_height = impeller_diameter * 1.2
        
        print(f"[PumpGeometry] Initialized with impeller diameter: {impeller_diameter}mm")
        print(f"[PumpGeometry] Casing dimensions: {self.casing_length:.1f} x {self.casing_width:.1f} x {self.casing_height:.1f} mm")
    
    def create_impeller(self) -> Tuple[object, gp_Pnt]:
        """
        Membuat geometri impeller dengan sudu.
        
        Returns:
        --------
        impeller_shape : TopoDS_Shape
            Shape impeller lengkap
        center_point : gp_Pnt
            Titik pusat impeller
        """
        print("[PumpGeometry] Creating impeller...")
        
        # Hub (pusat impeller) - silinder
        hub_height = self.impeller_radius * 0.4
        hub_axis = gp_Ax2(gp_Pnt(0, 0, -hub_height/2), gp_Dir(0, 0, 1))
        hub = BRepPrimAPI_MakeCylinder(hub_axis, self.hub_radius, hub_height).Shape()
        
        # Shroud (ring luar) - silinder tipis
        shroud_height = self.impeller_radius * 0.15
        shroud_inner_radius = self.impeller_radius - 5  # Tebal shroud 5mm
        shroud_axis = gp_Ax2(gp_Pnt(0, 0, -shroud_height/2), gp_Dir(0, 0, 1))
        shroud_outer = BRepPrimAPI_MakeCylinder(shroud_axis, self.impeller_radius, shroud_height).Shape()
        shroud_inner = BRepPrimAPI_MakeCylinder(shroud_axis, shroud_inner_radius, shroud_height).Shape()
        
        # Blade (sudu) - simplified sebagai segmen
        blades = self._create_blades()
        
        # Fuse all components
        impeller = BRepAlgoAPI_Fuse(hub, shroud_outer).Shape()
        impeller = BRepAlgoAPI_Fuse(impeller, shroud_inner).Shape()
        
        for blade in blades:
            impeller = BRepAlgoAPI_Fuse(impeller, blade).Shape()
        
        center = gp_Pnt(0, 0, 0)
        print(f"[PumpGeometry] Impeller created with {self.impeller_blades} blades")
        
        return impeller, center
    
    def _create_blades(self) -> List[object]:
        """
        Membuat sudu impeller (simplified geometry).
        
        Returns:
        --------
        blades : list of TopoDS_Shape
            List shape sudu
        """
        blades = []
        blade_height = self.impeller_radius * 0.25
        blade_thickness = 3.0  # mm
        
        for i in range(self.impeller_blades):
            angle = (2 * math.pi * i) / self.impeller_blades
            
            # Create blade as a curved box (simplified)
            # Using multiple small cylinders to approximate blade shape
            num_segments = 5
            blade_segments = []
            
            for j in range(num_segments):
                t = j / (num_segments - 1)
                r = self.hub_radius + t * (self.impeller_radius - self.hub_radius - 10)
                blade_angle = angle + t * (math.pi / 6)  # Twist angle
                
                x = r * math.cos(blade_angle)
                y = r * math.sin(blade_angle)
                
                # Small cylinder for each segment
                segment_axis = gp_Ax2(gp_Pnt(x, y, 0), gp_Dir(0, 0, 1))
                segment = BRepPrimAPI_MakeCylinder(
                    segment_axis, 
                    blade_thickness/2, 
                    blade_height
                ).Shape()
                blade_segments.append(segment)
            
            # Fuse segments
            if blade_segments:
                blade = blade_segments[0]
                for segment in blade_segments[1:]:
                    blade = BRepAlgoAPI_Fuse(blade, segment).Shape()
                blades.append(blade)
        
        return blades
    
    def create_casing(self) -> object:
        """
        Membuat casing volute pompa.
        
        Returns:
        --------
        casing : TopoDS_Shape
            Shape casing lengkap dengan flange
        """
        print("[PumpGeometry] Creating casing...")
        
        # Main casing body - rounded box approximation using cylinder
        casing_radius = self.impeller_radius + self.casing_thickness + 20
        casing_length = self.casing_length
        
        # Main cylindrical body
        casing_axis = gp_Ax2(gp_Pnt(0, 0, -casing_length/4), gp_Dir(0, 0, 1))
        casing_body = BRepPrimAPI_MakeCylinder(casing_axis, casing_radius, casing_length/2).Shape()
        
        # Suction flange (inlet) - extended cylinder
        suction_length = 80
        suction_axis = gp_Ax2(gp_Pnt(0, 0, -casing_length/4 - suction_length), gp_Dir(0, 0, 1))
        suction_flange = BRepPrimAPI_MakeCylinder(suction_axis, self.suction_radius + 10, suction_length).Shape()
        
        # Suction pipe
        suction_pipe_axis = gp_Ax2(gp_Pnt(0, 0, -casing_length/4 - suction_length - 50), gp_Dir(0, 0, 1))
        suction_pipe = BRepPrimAPI_MakeCylinder(suction_pipe_axis, self.suction_radius, 50).Shape()
        
        # Discharge flange (outlet) - positioned at volute tongue
        discharge_angle = math.pi / 4  # 45 degrees
        discharge_x = (casing_radius + 30) * math.cos(discharge_angle)
        discharge_y = (casing_radius + 30) * math.sin(discharge_angle)
        
        # Create discharge pipe at angle
        discharge_dir = gp_Dir(math.cos(discharge_angle), math.sin(discharge_angle), 0)
        discharge_axis = gp_Ax2(gp_Pnt(discharge_x, discharge_y, 0), discharge_dir)
        discharge_pipe = BRepPrimAPI_MakeCylinder(discharge_axis, self.discharge_radius, 100).Shape()
        
        # Discharge flange
        flange_start = gp_Pnt(
            discharge_x + 80 * math.cos(discharge_angle),
            discharge_y + 80 * math.sin(discharge_angle),
            0
        )
        discharge_flange_axis = gp_Ax2(flange_start, discharge_dir)
        discharge_flange = BRepPrimAPI_MakeCylinder(
            discharge_flange_axis, 
            self.discharge_radius + 10, 
            20
        ).Shape()
        
        # Fuse all casing components
        casing = BRepAlgoAPI_Fuse(casing_body, suction_flange).Shape()
        casing = BRepAlgoAPI_Fuse(casing, suction_pipe).Shape()
        casing = BRepAlgoAPI_Fuse(casing, discharge_pipe).Shape()
        casing = BRepAlgoAPI_Fuse(casing, discharge_flange).Shape()
        
        print(f"[PumpGeometry] Casing created with suction dia: {self.suction_diameter}mm, discharge dia: {self.discharge_diameter}mm")
        
        return casing
    
    def create_bearing(self, position: str = 'DE') -> Tuple[object, gp_Pnt]:
        """
        Membuat geometri ball bearing.
        
        Parameters:
        -----------
        position : str
            'DE' (Drive End) atau 'NDE' (Non-Drive End)
            
        Returns:
        --------
        bearing_shape : TopoDS_Shape
            Shape bearing
        center_point : gp_Pnt
            Titik pusat bearing
        """
        print(f"[PumpGeometry] Creating {position} bearing...")
        
        # Bearing position along shaft
        if position == 'DE':
            z_pos = self.casing_length / 2 + 20
        else:  # NDE
            z_pos = -self.casing_length / 4 - 100 - 20
        
        center = gp_Pnt(0, 0, z_pos)
        
        # Outer race
        outer_axis = gp_Ax2(center, gp_Dir(0, 0, 1))
        outer_race = BRepPrimAPI_MakeCylinder(
            outer_axis, 
            self.bearing_outer_radius, 
            self.bearing_width
        ).Shape()
        
        # Inner race
        inner_axis = gp_Ax2(center, gp_Dir(0, 0, 1))
        inner_race = BRepPrimAPI_MakeCylinder(
            inner_axis, 
            self.bearing_inner_radius, 
            self.bearing_width
        ).Shape()
        
        # Bearing housing (simplified)
        housing_radius = self.bearing_outer_radius + 15
        housing = BRepPrimAPI_MakeCylinder(outer_axis, housing_radius, self.bearing_width).Shape()
        
        # Balls (simplified as torus)
        ball_radius = (self.bearing_outer_radius - self.bearing_inner_radius) / 2 - 1
        ball_center_radius = (self.bearing_outer_radius + self.bearing_inner_radius) / 2
        
        # Fuse bearing components
        bearing = BRepAlgoAPI_Fuse(outer_race, inner_race).Shape()
        bearing = BRepAlgoAPI_Fuse(bearing, housing).Shape()
        
        print(f"[PumpGeometry] Bearing {position}: ID={self.bearing_inner_dia}mm, OD={self.bearing_outer_dia}mm, W={self.bearing_width}mm")
        
        return bearing, center
    
    def create_seal(self) -> Tuple[object, gp_Pnt]:
        """
        Membuat geometri mechanical seal.
        
        Returns:
        --------
        seal_shape : TopoDS_Shape
            Shape mechanical seal
        center_point : gp_Pnt
            Titik pusat seal
        """
        print("[PumpGeometry] Creating mechanical seal...")
        
        # Seal position (between bearing and casing)
        z_pos = self.casing_length / 4
        center = gp_Pnt(0, 0, z_pos)
        
        # Seal housing
        seal_outer_radius = self.shaft_radius + 25
        seal_width = 15.0
        
        seal_axis = gp_Ax2(center, gp_Dir(0, 0, 1))
        seal_housing = BRepPrimAPI_MakeCylinder(seal_axis, seal_outer_radius, seal_width).Shape()
        
        # Seal faces (stationary and rotating)
        face_thickness = 2.0
        face_radius = self.shaft_radius + 20
        
        # Stationary face
        stationary_axis = gp_Ax2(gp_Pnt(0, 0, z_pos - face_thickness/2), gp_Dir(0, 0, 1))
        stationary_face = BRepPrimAPI_MakeCylinder(stationary_axis, face_radius, face_thickness).Shape()
        
        # Rotating face
        rotating_axis = gp_Ax2(gp_Pnt(0, 0, z_pos + face_thickness/2), gp_Dir(0, 0, 1))
        rotating_face = BRepPrimAPI_MakeCylinder(rotating_axis, face_radius, face_thickness).Shape()
        
        # Shaft passing through seal
        shaft_axis = gp_Ax2(center, gp_Dir(0, 0, 1))
        shaft = BRepPrimAPI_MakeCylinder(shaft_axis, self.shaft_radius, seal_width).Shape()
        
        # Fuse seal components
        seal = BRepAlgoAPI_Fuse(seal_housing, stationary_face).Shape()
        seal = BRepAlgoAPI_Fuse(seal, rotating_face).Shape()
        
        print(f"[PumpGeometry] Mechanical seal created at z={z_pos}mm")
        
        return seal, center
    
    def create_shaft(self) -> object:
        """
        Membuat geometri poros pompa.
        
        Returns:
        --------
        shaft : TopoDS_Shape
            Shape poros lengkap
        """
        print("[PumpGeometry] Creating shaft...")
        
        # Shaft extends from NDE bearing through casing to DE bearing
        shaft_length = self.casing_length + 200  # Extra length for bearings
        
        shaft_axis = gp_Ax2(gp_Pnt(0, 0, -shaft_length/2), gp_Dir(0, 0, 1))
        shaft = BRepPrimAPI_MakeCylinder(shaft_axis, self.shaft_radius, shaft_length).Shape()
        
        print(f"[PumpGeometry] Shaft created: diameter={self.shaft_diameter}mm, length={shaft_length}mm")
        
        return shaft
    
    def assemble_pump(self) -> object:
        """
        Merakit semua komponen pompa menjadi satu kesatuan.
        
        Returns:
        --------
        assembly : TopoDS_Shape
            Shape lengkap pompa
        """
        print("[PumpGeometry] Assembling pump components...")
        
        # Create all components
        impeller, impeller_center = self.create_impeller()
        casing = self.create_casing()
        bearing_de, _ = self.create_bearing('DE')
        bearing_nde, _ = self.create_bearing('NDE')
        seal, _ = self.create_seal()
        shaft = self.create_shaft()
        
        # Assemble by fusing all components
        # Note: In real assembly, we might use Boolean operations differently
        # For visualization, we fuse them together
        assembly = BRepAlgoAPI_Fuse(casing, shaft).Shape()
        assembly = BRepAlgoAPI_Fuse(assembly, impeller).Shape()
        assembly = BRepAlgoAPI_Fuse(assembly, bearing_de).Shape()
        assembly = BRepAlgoAPI_Fuse(assembly, bearing_nde).Shape()
        assembly = BRepAlgoAPI_Fuse(assembly, seal).Shape()
        
        print("[PumpGeometry] Pump assembly completed")
        
        return assembly
    
    def export_step(self, shape: object, filename: str = "pump_assembly.stp") -> bool:
        """
        Mengeksport shape ke file STEP.
        
        Parameters:
        -----------
        shape : TopoDS_Shape
            Shape yang akan dieksport
        filename : str
            Nama file output
            
        Returns:
        --------
        success : bool
            True jika berhasil, False jika gagal
        """
        try:
            # Create output directory if not exists
            output_dir = os.path.dirname(filename)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
                print(f"[PumpGeometry] Created output directory: {output_dir}")
            
            # Initialize STEP writer
            step_writer = STEPControl_Writer()
            Interface_Static.SetCVal("write.step.schema", "AP214")
            
            # Transfer shape to STEP format
            step_writer.Transfer(shape, STEPControl_AsIs)
            
            # Write file
            status = step_writer.Write(filename)
            
            if status == 1:  # IFSelect_RetDone
                print(f"[PumpGeometry] Successfully exported to: {filename}")
                return True
            else:
                print(f"[PumpGeometry] Failed to export STEP file. Status: {status}")
                return False
                
        except Exception as e:
            print(f"[PumpGeometry] Error exporting STEP: {str(e)}")
            return False


def build_pump_assembly(output_file: str = "output/pump_assembly.stp") -> object:
    """
    Fungsi utama untuk membangun dan mengeksport model pompa.
    
    Parameters:
    -----------
    output_file : str
        Path file output STEP
        
    Returns:
    --------
    assembly : TopoDS_Shape
        Shape lengkap pompa
    """
    print("=" * 60)
    print("BUILDING PUMP ASSEMBLY")
    print("=" * 60)
    
    # Create pump geometry
    pump = PumpGeometry(
        impeller_diameter=200.0,
        impeller_blades=6,
        impeller_hub_diameter=50.0,
        suction_diameter=80.0,
        discharge_diameter=50.0,
        bearing_inner_dia=40.0,
        bearing_outer_dia=80.0,
        bearing_width=20.0,
        shaft_diameter=40.0
    )
    
    # Assemble all components
    assembly = pump.assemble_pump()
    
    # Export to STEP
    success = pump.export_step(assembly, output_file)
    
    if success:
        print(f"\n[PumpGeometry] Pump assembly saved to: {output_file}")
        # Get file size
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            print(f"[PumpGeometry] File size: {file_size / 1024:.2f} KB")
    else:
        print(f"\n[PumpGeometry] Warning: Failed to save STEP file")
    
    print("=" * 60)
    
    return assembly


if __name__ == "__main__":
    # Test the geometry creation
    assembly = build_pump_assembly()
    print("\nPump geometry created successfully!")
    print("Run 'python main.py' for full digital twin system.")
