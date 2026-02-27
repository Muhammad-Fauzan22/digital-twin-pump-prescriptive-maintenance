"""
iot_simulator.py
================
Real-time data streaming simulator untuk Digital Twin.
Mendukung: MQTT, OPC UA, dan WebSocket streaming.
"""

import os
import json
import time
import threading
import queue
import random
from datetime import datetime
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, asdict
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SensorReading:
    """Struktur data sensor reading."""
    timestamp: str
    sensor_id: str
    sensor_type: str
    value: float
    unit: str
    quality: str = "good"  # good, bad, uncertain


class IoTSimulator:
    """
    Simulator untuk IoT data streaming dari sensor pompa.
    """
    
    def __init__(self,
                 pump_id: str = "CP02-241-P9011B",
                 sampling_interval: float = 1.0):
        """
        Inisialisasi IoT simulator.
        
        Parameters:
        -----------
        pump_id : str
            ID pompa
        sampling_interval : float
            Interval sampling dalam detik
        """
        self.pump_id = pump_id
        self.sampling_interval = sampling_interval
        
        # Sensor definitions
        self.sensors = {
            'vibration': {'unit': 'mm/s', 'range': (0, 15), 'threshold': 7.1},
            'temperature': {'unit': '°C', 'range': (20, 100), 'threshold': 80},
            'pressure_suction': {'unit': 'bar', 'range': (0, 2), 'threshold': 0.5},
            'pressure_discharge': {'unit': 'bar', 'range': (1, 10), 'threshold': 5},
            'flow_rate': {'unit': 'm³/h', 'range': (0, 150), 'threshold': 100},
            'current': {'unit': 'A', 'range': (0, 50), 'threshold': 35},
            'rpm': {'unit': 'RPM', 'range': (2800, 3100), 'threshold': 2950},
            'efficiency': {'unit': '%', 'range': (0, 100), 'threshold': 70},
            'npsh': {'unit': 'm', 'range': (0, 15), 'threshold': 3},
        }
        
        # Data queue for streaming
        self.data_queue = queue.Queue(maxsize=1000)
        
        # Callbacks for data handlers
        self.callbacks: List[Callable] = []
        
        # State
        self.is_streaming = False
        self.current_condition = 'normal'
        
        # Simulation parameters
        self.condition_params = {
            'normal': {
                'vibration': (2.0, 0.5),
                'temperature': (40, 5),
                'efficiency': (80, 5),
            },
            'pre_bearing': {
                'vibration': (5.5, 1.0),
                'temperature': (55, 8),
                'efficiency': (72, 5),
            },
            'pre_seal': {
                'vibration': (4.0, 0.8),
                'temperature': (50, 6),
                'efficiency': (68, 6),
            },
            'pre_hydraulic': {
                'vibration': (6.0, 1.5),
                'temperature': (60, 10),
                'efficiency': (65, 8),
            }
        }
        
        logger.info(f"[IoT] Simulator initialized for pump: {pump_id}")
    
    def add_callback(self, callback: Callable):
        """Add callback untuk data handler."""
        self.callbacks.append(callback)
    
    def set_condition(self, condition: str):
        """Set kondisi pompa untuk simulasi."""
        if condition in self.condition_params:
            self.current_condition = condition
            logger.info(f"[IoT] Condition set to: {condition}")
        else:
            logger.warning(f"[IoT] Unknown condition: {condition}")
    
    def generate_reading(self, sensor_name: str) -> SensorReading:
        """
        Generate single sensor reading dengan noise dan drift.
        
        Parameters:
        -----------
        sensor_name : str
            Nama sensor
            
        Returns:
        --------
        reading : SensorReading
            Data reading
        """
        sensor_info = self.sensors[sensor_name]
        params = self.condition_params[self.current_condition].get(sensor_name, (50, 10))
        
        # Generate base value
        base_value = params[0] + random.gauss(0, params[1])
        
        # Add long-term drift (for degradation simulation)
        drift = random.uniform(-0.01, 0.01)
        value = base_value + drift
        
        # Clamp to range
        min_val, max_val = sensor_info['range']
        value = max(min_val, min(max_val, value))
        
        # Determine quality
        threshold = sensor_info['threshold']
        if value > threshold * 1.5:
            quality = "bad"
        elif value > threshold:
            quality = "uncertain"
        else:
            quality = "good"
        
        reading = SensorReading(
            timestamp=datetime.now().isoformat(),
            sensor_id=f"{self.pump_id}_{sensor_name}",
            sensor_type=sensor_name,
            value=round(value, 3),
            unit=sensor_info['unit'],
            quality=quality
        )
        
        return reading
    
    def generate_all_readings(self) -> List[SensorReading]:
        """Generate readings dari semua sensor."""
        readings = []
        for sensor_name in self.sensors.keys():
            reading = self.generate_reading(sensor_name)
            readings.append(reading)
        return readings
    
    def start_streaming(self):
        """Start streaming data."""
        if self.is_streaming:
            logger.warning("[IoT] Already streaming")
            return
        
        self.is_streaming = True
        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()
        logger.info("[IoT] Streaming started")
    
    def stop_streaming(self):
        """Stop streaming data."""
        self.is_streaming = False
        if hasattr(self, 'stream_thread'):
            self.stream_thread.join(timeout=5)
        logger.info("[IoT] Streaming stopped")
    
    def _stream_loop(self):
        """Main streaming loop."""
        while self.is_streaming:
            try:
                # Generate readings
                readings = self.generate_all_readings()
                
                # Add to queue
                for reading in readings:
                    self.data_queue.put(reading)
                    
                    # Call callbacks
                    for callback in self.callbacks:
                        try:
                            callback(reading)
                        except Exception as e:
                            logger.error(f"[IoT] Callback error: {e}")
                
                # Wait for next interval
                time.sleep(self.sampling_interval)
                
            except Exception as e:
                logger.error(f"[IoT] Stream loop error: {e}")
                time.sleep(1)
    
    def get_latest_readings(self, n: int = 10) -> List[SensorReading]:
        """Get n latest readings dari queue."""
        readings = []
        try:
            for _ in range(min(n, self.data_queue.qsize())):
                readings.append(self.data_queue.get_nowait())
        except queue.Empty:
            pass
        return readings


class MQTTPublisher:
    """
    MQTT publisher untuk streaming data ke broker.
    """
    
    def __init__(self,
                 broker: str = "localhost",
                 port: int = 1883,
                 topic_prefix: str = "pump/digitaltwin"):
        """
        Inisialisasi MQTT publisher.
        
        Parameters:
        -----------
        broker : str
            MQTT broker address
        port : int
            MQTT broker port
        topic_prefix : str
            Topic prefix untuk semua messages
        """
        self.broker = broker
        self.port = port
        self.topic_prefix = topic_prefix
        self.client = None
        self.is_connected = False
        
        # Try to import paho-mqtt
        try:
            import paho.mqtt.client as mqtt
            self.mqtt = mqtt
            self._mqtt_available = True
        except ImportError:
            logger.warning("[MQTT] paho-mqtt not available, using simulation mode")
            self._mqtt_available = False
        
        logger.info(f"[MQTT] Publisher initialized: {broker}:{port}")
    
    def connect(self) -> bool:
        """Connect ke MQTT broker."""
        if not self._mqtt_available:
            logger.warning("[MQTT] MQTT not available, skipping connection")
            return False
        
        try:
            self.client = self.mqtt.Client()
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect
            
            self.client.connect(self.broker, self.port, 60)
            self.client.loop_start()
            
            # Wait for connection
            for _ in range(10):
                if self.is_connected:
                    break
                time.sleep(0.1)
            
            return self.is_connected
            
        except Exception as e:
            logger.error(f"[MQTT] Connection error: {e}")
            return False
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback when connected."""
        if rc == 0:
            self.is_connected = True
            logger.info("[MQTT] Connected to broker")
        else:
            logger.error(f"[MQTT] Connection failed with code: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Callback when disconnected."""
        self.is_connected = False
        logger.warning("[MQTT] Disconnected from broker")
    
    def publish(self, topic: str, payload: str, qos: int = 1):
        """Publish message ke topic."""
        if not self.is_connected or self.client is None:
            # Simulation mode - just log
            logger.debug(f"[MQTT-SIM] {topic}: {payload[:50]}...")
            return
        
        full_topic = f"{self.topic_prefix}/{topic}"
        self.client.publish(full_topic, payload, qos)
    
    def publish_reading(self, reading: SensorReading):
        """Publish sensor reading."""
        topic = f"{reading.sensor_type}"
        payload = json.dumps(asdict(reading))
        self.publish(topic, payload)
    
    def disconnect(self):
        """Disconnect dari broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            self.is_connected = False
            logger.info("[MQTT] Disconnected")


class OPCUAServer:
    """
    OPC UA server untuk industrial interoperability.
    """
    
    def __init__(self, 
                 endpoint: str = "opc.tcp://localhost:4840"):
        """
        Inisialisasi OPC UA server.
        
        Parameters:
        -----------
        endpoint : str
            OPC UA endpoint
        """
        self.endpoint = endpoint
        self.server = None
        self.is_running = False
        
        # Try to import opcua
        try:
            from opcua import Server
            self.Server = Server
            self._opcua_available = True
        except ImportError:
            logger.warning("[OPCUA] opcua-asyncio not available, using simulation mode")
            self._opcua_available = False
        
        logger.info(f"[OPCUA] Server initialized: {endpoint}")
    
    def start(self) -> bool:
        """Start OPC UA server."""
        if not self._opcua_available:
            logger.warning("[OPCUA] OPC UA not available, skipping server start")
            return False
        
        try:
            self.server = Server()
            self.server.set_endpoint(self.endpoint)
            
            # Register namespace
            uri = "http://pump.digitaltwin.local"
            idx = self.server.register_namespace(uri)
            
            # Create objects
            pump = self.server.objects.add_object(idx, "Pump")
            
            # Add variables for each sensor
            self.variables = {}
            sensor_types = ['vibration', 'temperature', 'pressure_suction', 
                          'pressure_discharge', 'flow_rate', 'current', 
                          'rpm', 'efficiency', 'npsh']
            
            for sensor in sensor_types:
                var = pump.add_variable(idx, sensor, 0.0)
                self.variables[sensor] = var
            
            self.server.start()
            self.is_running = True
            
            logger.info(f"[OPCUA] Server started: {self.endpoint}")
            return True
            
        except Exception as e:
            logger.error(f"[OPCUA] Server start error: {e}")
            return False
    
    def update_values(self, readings: List[SensorReading]):
        """Update OPC UA node values."""
        if not self.is_running:
            return
        
        for reading in readings:
            sensor_type = reading.sensor_type
            if sensor_type in self.variables:
                try:
                    self.variables[sensor_type].set_value(reading.value)
                except Exception as e:
                    logger.error(f"[OPCUA] Value update error: {e}")
    
    def stop(self):
        """Stop OPC UA server."""
        if self.server:
            self.server.stop()
            self.is_running = False
            logger.info("[OPCUA] Server stopped")


class WebSocketHandler:
    """
    WebSocket handler untuk real-time web dashboard.
    """
    
    def __init__(self, port: int = 8765):
        """
        Inisialisasi WebSocket handler.
        
        Parameters:
        -----------
        port : int
            WebSocket server port
        """
        self.port = port
        self.clients = set()
        self.server = None
        
        # Try to import websockets
        try:
            import websockets
            self.websockets = websockets
            self._ws_available = True
        except ImportError:
            logger.warning("[WebSocket] websockets not available, using simulation")
            self._ws_available = False
        
        logger.info(f"[WebSocket] Handler initialized: port {port}")
    
    async def handle_client(self, websocket, path):
        """Handle WebSocket client connection."""
        self.clients.add(websocket)
        logger.info(f"[WebSocket] Client connected: {websocket.remote_address}")
        
        try:
            async for message in websocket:
                # Echo back or process message
                logger.debug(f"[WebSocket] Received: {message}")
                
        except Exception as e:
            logger.error(f"[WebSocket] Client error: {e}")
        finally:
            self.clients.remove(websocket)
            logger.info(f"[WebSocket] Client disconnected")
    
    async def broadcast(self, message: str):
        """Broadcast message ke semua clients."""
        if self.clients:
            await asyncio.gather(
                *[client.send(message) for client in self.clients],
                return_exceptions=True
            )
    
    def broadcast_readings(self, readings: List[SensorReading]):
        """Broadcast sensor readings."""
        if not self._ws_available:
            # Simulation - just log
            logger.debug(f"[WebSocket-SIM] Broadcasting {len(readings)} readings")
            return
        
        # Note: In real implementation, this would use asyncio
        # For now, we provide the interface
        pass


def run_iot_pipeline(pump_id: str = "CP02-241-P9011B",
                     mqtt_broker: str = "localhost",
                     use_mqtt: bool = True,
                     use_opcua: bool = False,
                     duration: int = 60):
    """
    Run full IoT pipeline dengan MQTT/OPC UA.
    
    Parameters:
    -----------
    pump_id : str
        ID pompa
    mqtt_broker : str
        MQTT broker address
    use_mqtt : bool
        Enable MQTT streaming
    use_opcua : bool
        Enable OPC UA server
    duration : int
        Duration dalam detik
    """
    print("=" * 60)
    print("IoT SIMULATION PIPELINE")
    print("=" * 60)
    
    # Initialize simulator
    simulator = IoTSimulator(pump_id=pump_id, sampling_interval=1.0)
    
    # Set initial condition
    conditions = ['normal', 'pre_bearing', 'pre_seal', 'pre_hydraulic']
    
    # Initialize publishers
    mqtt_pub = None
    if use_mqtt:
        mqtt_pub = MQTTPublisher(broker=mqtt_broker)
        mqtt_pub.connect()
        simulator.add_callback(mqtt_pub.publish_reading)
    
    # Initialize OPC UA
    opcua_server = None
    if use_opcua:
        opcua_server = OPCUAServer()
        opcua_server.start()
    
    # Start streaming
    simulator.start_streaming()
    
    print(f"[IoT] Streaming for {duration} seconds...")
    print(f"[IoT] MQTT: {'enabled' if use_mqtt else 'disabled'}")
    print(f"[IoT] OPC UA: {'enabled' if use_opcua else 'disabled'}")
    
    # Change conditions during streaming
    start_time = time.time()
    condition_index = 0
    
    try:
        while time.time() - start_time < duration:
            # Change condition every 15 seconds
            elapsed = time.time() - start_time
            new_index = int(elapsed // 15) % len(conditions)
            
            if new_index != condition_index:
                condition_index = new_index
                simulator.set_condition(conditions[condition_index])
            
            # Get latest readings
            readings = simulator.get_latest_readings(5)
            if readings:
                print(f"[{elapsed:.1f}s] Condition: {simulator.current_condition}")
                for r in readings[:3]:  # Print first 3
                    print(f"  {r.sensor_type}: {r.value:.2f} {r.unit} [{r.quality}]")
            
            time.sleep(5)
    
    except KeyboardInterrupt:
        print("\n[IoT] Interrupted by user")
    
    finally:
        # Cleanup
        simulator.stop_streaming()
        
        if mqtt_pub:
            mqtt_pub.disconnect()
        
        if opcua_server:
            opcua_server.stop()
        
        print("[IoT] Pipeline stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Run simulation
    run_iot_pipeline(duration=30)
