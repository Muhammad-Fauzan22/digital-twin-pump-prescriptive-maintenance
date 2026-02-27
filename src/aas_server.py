"""
aas_server.py
=============
Asset Administration Shell (AAS) server dan OPC UA integration
untuk industrial interoperability (Industry 4.0/5.0).

Mendukung:
- AAS server dengan REST API
- OPC UA server untuk real-time data
- MQTT integration untuk streaming
- JSON metadata exchange
"""

import os
import json
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging
import socket
import struct

logger = logging.getLogger(__name__)


@dataclass
class AssetAdministrationShell:
    """
    Asset Administration Shell (AAS) structure untuk digital twin.
    Sesuai dengan baS Spec IDTA 02001-1-1.
    """
    asset_id: str
    asset_kind: str = "Instance"
    manufacturer_name: str = ""
    manufacturer_product_designation: str = ""
    serial_number: str = ""
    year_of_construction: int = 2024
    
    # Submodels
    identification: Dict = field(default_factory=dict)
    technical_data: Dict = field(default_factory=dict)
    operating_data: Dict = field(default_factory=dict)
    maintenance_data: Dict = field(default_factory=dict)
    condition_monitoring: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary untuk JSON serialization."""
        return {
            "assetId": self.asset_id,
            "assetKind": self.asset_kind,
            "displayName": [
                {"language": "en", "text": self.manufacturer_product_designation}
            ],
            "description": [
                {"language": "en", "text": f"{self.manufacturer_name} - {self.manufacturer_product_designation}"}
            ],
            "administrativeInformation": {
                "version": "1.0.0",
                "revision": "1"
            },
            "derivedFrom": None,
            "submodels": self._build_submodels()
        }
    
    def _build_submodels(self) -> List[Dict]:
        """Build submodel references."""
        return [
            {
                "keys": [{"type": "Submodel", "id": "identification"}]
            },
            {
                "keys": [{"type": "Submodel", "id": "technical_data"}]
            },
            {
                "keys": [{"type": "Submodel", "id": "operating_data"}]
            },
            {
                "keys": [{"type": "Submodel", "id": "maintenance_data"}]
            },
            {
                "keys": [{"type": "Submodel", "id": "condition_monitoring"}]
            }
        ]


class AASSubmodel:
    """
    Submodel untuk AAS.
    """
    
    def __init__(self, submodel_id: str):
        self.submodel_id = submodel_id
        self.properties: Dict[str, Any] = {}
        self.operations: List[Dict] = []
        self.events: List[Dict] = []
    
    def add_property(self, 
                    property_id: str, 
                    value: Any,
                    semantic_id: Optional[str] = None,
                    unit: Optional[str] = None,
                    unit_id: Optional[str] = None):
        """Add property ke submodel."""
        prop = {
            "idShort": property_id,
            "value": value,
            "valueType": self._get_value_type(value)
        }
        
        if semantic_id:
            prop["semanticId"] = {
                "keys": [{"type": "ConceptDescription", "id": semantic_id}]
            }
        
        if unit:
            prop["unit"] = unit
        if unit_id:
            prop["unitId"] = unit_id
        
        self.properties[property_id] = prop
    
    def _get_value_type(self, value: Any) -> str:
        """Get JSON schema type untuk value."""
        if isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "integer"
        elif isinstance(value, float):
            return "double"
        elif isinstance(value, str):
            return "string"
        elif isinstance(value, list):
            return "array"
        elif isinstance(value, dict):
            return "object"
        else:
            return "string"
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "idShort": self.submodel_id,
            "submodelElements": [
                {"property": prop} for prop in self.properties.values()
            ] + [
                {"operation": op} for op in self.operations
            ] + [
                {"event": ev} for ev in self.events
            ]
        }


class OPCUAClient:
    """
    OPC UA Client untuk membaca data dari PLC/Scada.
    """
    
    def __init__(self, 
                 endpoint: str = "opc.tcp://localhost:4840",
                 node_ids: Optional[Dict[str, str]] = None):
        """
        Inisialisasi OPC UA client.
        
        Parameters:
        -----------
        endpoint : str
            OPC UA server endpoint
        node_ids : dict
            Dictionary mapping names ke OPC UA node IDs
        """
        self.endpoint = endpoint
        self.client = None
        self.connected = False
        
        # Default node IDs untuk pump
        self.node_ids = node_ids or {
            'vibration': 'ns=2;i=1',
            'temperature': 'ns=2;i=2',
            'pressure_suction': 'ns=2;i=3',
            'pressure_discharge': 'ns=2;i=4',
            'flow_rate': 'ns=2;i=5',
            'current': 'ns=2;i=6',
            'rpm': 'ns=2;i=7',
            'efficiency': 'ns=2;i=8',
            'npsh': 'ns=2;i=9',
            'status': 'ns=2;i=10'
        }
        
        # Try to import opcua
        try:
            from opcua import Client
            self.Client = Client
            self._opcua_available = True
        except ImportError:
            logger.warning("[OPCUA] opcua library not available")
            self._opcua_available = False
    
    def connect(self) -> bool:
        """Connect ke OPC UA server."""
        if not self._opcua_available:
            logger.warning("[OPCUA] OPC UA not available")
            return False
        
        try:
            self.client = self.Client(self.endpoint)
            self.client.connect()
            self.connected = True
            logger.info(f"[OPCUA] Connected to: {self.endpoint}")
            return True
        except Exception as e:
            logger.error(f"[OPCUA] Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Disconnect dari server."""
        if self.client:
            self.client.disconnect()
            self.connected = False
            logger.info("[OPCUA] Disconnected")
    
    def read_node(self, node_id: str) -> Optional[Any]:
        """Read value dari node."""
        if not self.connected or not self.client:
            return None
        
        try:
            node = self.client.get_node(node_id)
            value = node.get_value()
            return value
        except Exception as e:
            logger.error(f"[OPCUA] Read error: {e}")
            return None
    
    def read_all_sensors(self) -> Dict[str, Any]:
        """Read all sensor values."""
        values = {}
        
        for sensor_name, node_id in self.node_ids.items():
            value = self.read_node(node_id)
            values[sensor_name] = value
        
        return values
    
    def subscribe(self, 
                 node_ids: List[str], 
                 callback: callable,
                 interval: float = 1.0):
        """
        Subscribe ke node changes.
        
        Parameters:
        -----------
        node_ids : list
            List node IDs
        callback : callable
            Callback function
        interval : float
            Subscription interval
        """
        if not self.connected:
            return
        
        try:
            # Create subscription
            subscription = self.client.create_subscription(interval, callback)
            
            # Subscribe to nodes
            for node_id in node_ids:
                node = self.client.get_node(node_id)
                subscription.subscribe_data_change(node)
            
            logger.info(f"[OPCUA] Subscribed to {len(node_ids)} nodes")
            
        except Exception as e:
            logger.error(f"[OPCUA] Subscribe error: {e}")


class AASServer:
    """
    Asset Administration Shell Server dengan REST API.
    """
    
    def __init__(self, 
                 host: str = "0.0.0.0",
                 port: int = 8080):
        """
        Inisialisasi AAS server.
        
        Parameters:
        -----------
        host : str
            Host address
        port : int
            Port number
        """
        self.host = host
        self.port = port
        
        # AAS instance
        self.aas = AssetAdministrationShell(
            asset_id="urn:pump:cp02-241-p9011b",
            manufacturer_name="Sulzer/Grundfos",
            manufacturer_product_designation="Amine Reflux Pump CP02-241-P9011B",
            serial_number="P9011B-2024-001",
            year_of_2024=2024
        )
        
        # Submodels
        self.submodels: Dict[str, AASSubmodel] = {}
        self._init_submodels()
        
        # Current sensor data
        self.current_data: Dict[str, Any] = {}
        
        # Try to import Flask
        try:
            from flask import Flask, jsonify, request
            self.Flask = Flask
            self.jsonify = jsonify
            self.request = request
            self._flask_available = True
        except ImportError:
            logger.warning("[AAS] Flask not available")
            self._flask_available = False
        
        logger.info(f"[AAS] Server initialized: {host}:{port}")
    
    def _init_submodels(self):
        """Initialize submodels."""
        # Identification submodel
        ident = AASSubmodel("identification")
        ident.add_property("manufacturerId", "SULZER-001")
        ident.add_property("modelNumber", "CP02-241")
        ident.add_property("serialNumber", self.aas.serial_number)
        ident.add_property("deviceClass", "Centrifugal Pump")
        ident.add_property("deviceType", "Amine Reflux")
        self.submodels["identification"] = ident
        
        # Technical data submodel
        tech = AASSubmodel("technical_data")
        tech.add_property("ratedPower", 15, unit="kW")
        tech.add_property("ratedSpeed", 2950, unit="RPM")
        tech.add_property("maxFlowRate", 150, unit="m³/h")
        tech.add_property("maxHead", 60, unit="m")
        tech.add_property("impellerDiameter", 200, unit="mm")
        tech.add_property("weight", 120, unit="kg")
        tech.add_property("yearOfConstruction", self.aas.year_of_construction)
        self.submodels["technical_data"] = tech
        
        # Operating data submodel
        ops = AASSubmodel("operating_data")
        ops.add_property("flowRate", 100, unit="m³/h")
        ops.add_property("head", 50, unit="m")
        ops.add_property("speed", 2950, unit="RPM")
        ops.add_property("powerConsumption", 12.5, unit="kW")
        ops.add_property("efficiency", 82, unit="%")
        ops.add_property("operatingHours", 0, unit="h")
        self.submodels["operating_data"] = ops
        
        # Maintenance data submodel
        maint = AASSubmodel("maintenance_data")
        maint.add_property("lastMaintenanceDate", "2024-01-01")
        maint.add_property("nextMaintenanceDate", "2024-07-01")
        maint.add_property("maintenanceInterval", 5000, unit="h")
        maint.add_property("operatingHoursSinceLastMaintenance", 0, unit="h")
        maint.add_property("condition", "Normal")
        self.submodels["maintenance_data"] = maint
        
        # Condition monitoring submodel
        cond = AASSubmodel("condition_monitoring")
        cond.add_property("vibration", 2.5, unit="mm/s")
        cond.add_property("temperature", 42, unit="°C")
        cond.add_property("npshMargin", 5.0, unit="m")
        cond.add_property("bearingCondition", "Good")
        cond.add_property("sealCondition", "Good")
        cond.add_property("remainingUsefulLife", 120, unit="days")
        cond.add_property("rpn", 45)
        self.submodels["condition_monitoring"] = cond
    
    def update_sensor_data(self, data: Dict[str, Any]):
        """
        Update sensor data.
        
        Parameters:
        -----------
        data : dict
            Sensor data dictionary
        """
        self.current_data = data
        
        # Update relevant submodels
        if "vibration" in data:
            self.submodels["condition_monitoring"].add_property(
                "vibration", data["vibration"], unit="mm/s"
            )
        if "temperature" in data:
            self.submodels["condition_monitoring"].add_property(
                "temperature", data["temperature"], unit="°C"
            )
        if "flow_rate" in data:
            self.submodels["operating_data"].add_property(
                "flowRate", data["flow_rate"], unit="m³/h"
            )
        if "efficiency" in data:
            self.submodels["operating_data"].add_property(
                "efficiency", data["efficiency"], unit="%"
            )
        if "rul" in data:
            self.submodels["condition_monitoring"].add_property(
                "remainingUsefulLife", data["rul"], unit="days"
            )
        if "rpn" in data:
            self.submodels["condition_monitoring"].add_property(
                "rpn", data["rpn"]
            )
        if "condition" in data:
            self.submodels["maintenance_data"].add_property(
                "condition", data["condition"]
            )
    
    def get_aas_json(self) -> Dict:
        """Get AAS as JSON."""
        return self.aas.to_dict()
    
    def get_submodel_json(self, submodel_id: str) -> Optional[Dict]:
        """Get submodel as JSON."""
        if submodel_id in self.submodels:
            return self.submodels[submodel_id].to_dict()
        return None
    
    def get_all_submodels(self) -> List[Dict]:
        """Get all submodels."""
        return [sm.to_dict() for sm in self.submodels.values()]
    
    def get_shell_descriptor(self) -> Dict:
        """Get AAS shell descriptor."""
        return {
            "id": self.aas.asset_id,
            "idShort": "Pump_CP02-241_P9011B",
            "displayName": [{"language": "en", "text": "Amine Reflux Pump CP02-241-P9011B"}],
            "description": [{"language": "en", "text": "Digital Twin Pump"}],
            "assetKind": self.aas.asset_kind,
            "submodels": self.aas._build_submodels()
        }
    
    def create_flask_app(self):
        """Create Flask app untuk REST API."""
        if not self._flask_available:
            logger.error("[AAS] Flask not available")
            return None
        
        app = self.Flask(__name__)
        
        @app.route('/')
        def index():
            return self.jsonify({
                "message": "Asset Administration Shell Server",
                "version": "1.0.0",
                "endpoints": [
                    "/aas",
                    "/aas/shell",
                    "/aas/submodels",
                    "/aas/submodels/<id>",
                    "/aas/submodels/condition_monitoring/properties",
                    "/data/current",
                    "/data/update"
                ]
            })
        
        @app.route('/aas', methods=['GET'])
        def get_aas():
            return self.jsonify(self.get_aas_json())
        
        @app.route('/aas/shell', methods=['GET'])
        def get_shell():
            return self.jsonify(self.get_shell_descriptor())
        
        @app.route('/aas/submodels', methods=['GET'])
        def get_submodels():
            return self.jsonify(self.get_all_submodels())
        
        @app.route('/aas/submodels/<submodel_id>', methods=['GET'])
        def get_submodel(submodel_id):
            submodel = self.get_submodel_json(submodel_id)
            if submodel:
                return self.jsonify(submodel)
            return self.jsonify({"error": "Submodel not found"}), 404
        
        @app.route('/aas/submodels/condition_monitoring/properties', methods=['GET'])
        def get_condition_properties():
            cond = self.submodels.get("condition_monitoring")
            if cond:
                return self.jsonify(cond.properties)
            return self.jsonify({"error": "Submodel not found"}), 404
        
        @app.route('/data/current', methods=['GET'])
        def get_current_data():
            return self.jsonify(self.current_data)
        
        @app.route('/data/update', methods=['POST'])
        def update_data():
            data = self.request.json
            self.update_sensor_data(data)
            return self.jsonify({"status": "updated", "timestamp": datetime.now().isoformat()})
        
        return app
    
    def run(self, debug: bool = False):
        """Run AAS server."""
        if not self._flask_available:
            logger.error("[AAS] Cannot run server: Flask not available")
            return
        
        app = self.create_flask_app()
        
        print(f"\n{'='*60}")
        print(f"🌐 AAS Server starting at: http://{self.host}:{self.port}")
        print(f"📋 Endpoints:")
        print(f"   - GET  /                    : Server info")
        print(f"   - GET  /aas                 : Full AAS")
        print(f"   - GET  /aas/shell           : Shell descriptor")
        print(f"   - GET  /aas/submodels       : List submodels")
        print(f"   - GET  /aas/submodels/<id>  : Get submodel")
        print(f"   - GET  /data/current        : Current sensor data")
        print(f"   - POST /data/update         : Update sensor data")
        print(f"{'='*60}\n")
        
        app.run(host=self.host, port=self.port, debug=debug)


class MQTTIntegration:
    """
    MQTT integration untuk streaming data ke cloud/edge.
    """
    
    def __init__(self,
                 broker: str = "localhost",
                 port: int = 1883,
                 topic_prefix: str = "industry/pump"):
        """
        Inisialisasi MQTT integration.
        
        Parameters:
        -----------
        broker : str
            MQTT broker
        port : int
            Broker port
        topic_prefix : str
            Topic prefix
        """
        self.broker = broker
        self.port = port
        self.topic_prefix = topic_prefix
        self.client = None
        self.connected = False
        
        try:
            import paho.mqtt.client as mqtt
            self.mqtt = mqtt
            self._mqtt_available = True
        except ImportError:
            logger.warning("[MQTT] paho-mqtt not available")
            self._mqtt_available = False
    
    def connect(self) -> bool:
        """Connect ke broker."""
        if not self._mqtt_available:
            return False
        
        try:
            self.client = self.mqtt.Client()
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect
            
            self.client.connect(self.broker, self.port, 60)
            self.client.loop_start()
            
            # Wait for connection
            for _ in range(10):
                if self.connected:
                    break
                time.sleep(0.1)
            
            return self.connected
            
        except Exception as e:
            logger.error(f"[MQTT] Connection error: {e}")
            return False
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback when connected."""
        if rc == 0:
            self.connected = True
            logger.info("[MQTT] Connected")
        else:
            logger.error(f"[MQTT] Connection failed: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Callback when disconnected."""
        self.connected = False
        logger.warning("[MQTT] Disconnected")
    
    def publish(self, topic: str, payload: str, qos: int = 1):
        """Publish message."""
        if not self.connected or not self.client:
            return
        
        full_topic = f"{self.topic_prefix}/{topic}"
        self.client.publish(full_topic, payload, qos)
    
    def publish_aas(self, aas_data: Dict):
        """Publish AAS data."""
        self.publish("aas", json.dumps(aas_data))
    
    def publish_sensor_data(self, sensor_data: Dict):
        """Publish sensor data."""
        self.publish("sensors", json.dumps(sensor_data))
    
    def publish_prediction(self, prediction: Dict):
        """Publish prediction results."""
        self.publish("prediction", json.dumps(prediction))
    
    def disconnect(self):
        """Disconnect."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False


def run_aas_server(host: str = "0.0.0.0", port: int = 8080):
    """
    Run AAS server.
    
    Parameters:
    -----------
    host : str
        Host
    port : int
        Port
    """
    print("=" * 60)
    print("ASSET ADMINISTRATION SHELL (AAS) SERVER")
    print("=" * 60)
    
    server = AASServer(host=host, port=port)
    
    # Add sample data
    server.update_sensor_data({
        'vibration': 2.5,
        'temperature': 42,
        'flow_rate': 100,
        'efficiency': 82,
        'npsh_margin': 5.0,
        'rul': 120,
        'rpn': 45,
        'condition': 'Normal'
    })
    
    # Run server
    server.run(debug=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Run AAS server
    run_aas_server()
