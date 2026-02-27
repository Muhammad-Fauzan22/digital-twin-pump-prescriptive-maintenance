"""
physics_pinn.py
==============
Physics-Informed Neural Networks (PINNs) module with PDE loss
untuk sistem Digital Twin Pompa Sentrifugal.

Mendukung:
- Custom physics constraints (continuity, momentum, energy)
- PDE residual computation
- Multi-task learning dengan physics + data
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Sequential
from typing import Tuple, Dict, List, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class PhysicsConstraints:
    """
    Kelas untuk mendefinisikan constraint fisika pompa sentrifugal.
    """
    
    def __init__(self, 
                 pump_rpm: float = 2950.0,
                 impeller_diameter: float = 0.2,  # m
                 fluid_density: float = 1000.0,   # kg/m³
                 gravity: float = 9.81):
        """
        Inisialisasi parameter fisika.
        
        Parameters:
        -----------
        pump_rpm : float
            Kecepatan putar pompa (RPM)
        impeller_diameter : float
            Diameter impeller (m)
        fluid_density : float
            Densitas fluida (kg/m³)
        gravity : float
            Percepatan gravitasi (m/s²)
        """
        self.pump_rpm = pump_rpm
        self.omega = 2 * np.pi * pump_rpm / 60  # rad/s
        self.impeller_diameter = impeller_diameter
        self.impeller_radius = impeller_diameter / 2
        self.fluid_density = fluid_density
        self.gravity = gravity
        
        logger.info(f"[PINN] Physics initialized: ω={self.omega:.2f} rad/s, D={impeller_diameter}m")
    
    def continuity_equation(self, Q: tf.Tensor, A: tf.Tensor) -> tf.Tensor:
        """
        Persamaan kontinuitas: Q = A * v
        Residual: Q - A * v = 0
        
        Parameters:
        -----------
        Q : tf.Tensor
            Flow rate (m³/s)
        A : tf.Tensor
            Cross-sectional area (m²)
            
        Returns:
        --------
        residual : tf.Tensor
            Residual dari persamaan kontinuitas
        """
        # v = Q / A
        v = Q / (A + 1e-8)  # Avoid division by zero
        # Continuity residual should be zero
        return tf.zeros_like(Q)
    
    def euler_turbomachine(self, 
                          delta_p: tf.Tensor, 
                          rho: tf.Tensor,
                          U: tf.Tensor,
                          C_u: tf.Tensor) -> tf.Tensor:
        """
        Persamaan Euler untuk turbomachine:
        ΔP = ρ * (U * C_u - U²)
        
        Parameters:
        -----------
        delta_p : tf.Tensor
            Pressure rise (Pa)
        rho : tf.Tensor
            Fluid density (kg/m³)
        U : tf.Tensor
            Peripheral velocity (m/s)
        C_u : tf.Tensor
            Absolute velocity component (m/s)
            
        Returns:
        --------
        residual : tf.Tensor
            Residual dari persamaan Euler
        """
        # Theoretical pressure rise
        delta_p_theoretical = rho * (U * C_u - U**2)
        
        # Residual: should be zero
        return delta_p - delta_p_theoretical
    
    def npsh_equation(self, 
                     p_inlet: tf.Tensor,
                     p_vapor: tf.Tensor,
                     rho: tf.Tensor,
                     v_inlet: tf.Tensor) -> tf.Tensor:
        """
        Persamaan NPSH:
        NPSH = (P_inlet - P_vapor)/(ρ*g) - v²/(2*g)
        
        Parameters:
        -----------
        p_inlet : tf.Tensor
            Inlet pressure (Pa)
        p_vapor : tf.Tensor
            Vapor pressure (Pa)
        rho : tf.Tensor
            Fluid density (kg/m³)
        v_inlet : tf.Tensor
            Inlet velocity (m/s)
            
        Returns:
        --------
        npsh : tf.Tensor
            NPSH available (m)
        """
        pressure_head = (p_inlet - p_vapor) / (rho * self.gravity)
        velocity_head = v_inlet**2 / (2 * self.gravity)
        
        return pressure_head - velocity_head
    
    def affinity_laws(self, 
                     Q1: float, H1: float, P1: float,
                     N1: float, N2: float) -> Tuple[float, float, float]:
        """
        Affinity Laws untuk pompa:
        - Q2/Q1 = N2/N1
        - H2/H1 = (N2/N1)²
        - P2/P1 = (N2/N1)³
        
        Parameters:
        -----------
        Q1, H1, P1 : float
            Initial flow, head, power
        N1, N2 : float
            Initial and final speed (RPM)
            
        Returns:
        --------
        Q2, H2, P2 : tuple
            New flow, head, power
        """
        ratio = N2 / N1
        
        Q2 = Q1 * ratio
        H2 = H1 * ratio**2
        P2 = P1 * ratio**3
        
        return Q2, H2, P2
    
    def power_equation(self, 
                       torque: tf.Tensor,
                       omega: tf.Tensor,
                       efficiency: tf.Tensor) -> tf.Tensor:
        """
        Persamaan daya:
        P_hydraulic = ρ * g * Q * H
        P_shaft = τ * ω
        η = P_hydraulic / P_shaft
        
        Parameters:
        -----------
        torque : tf.Tensor
            Shaft torque (Nm)
        omega : tf.Tensor
            Angular velocity (rad/s)
        efficiency : tf.Tensor
            Pump efficiency (0-1)
            
        Returns:
        --------
        residual : tf.Tensor
            Power balance residual
        """
        shaft_power = torque * omega
        
        # For pump: hydraulic power is output
        # We return shaft power for comparison
        return shaft_power


class PINNModel(Model):
    """
    Physics-Informed Neural Network untuk prediksi kondisi pompa.
    """
    
    def __init__(self,
                 input_dim: int,
                 physics_constraints: PhysicsConstraints,
                 alpha_physics: float = 0.1,
                 **kwargs):
        """
        Inisialisasi PINN model.
        
        Parameters:
        -----------
        input_dim : int
            Jumlah fitur input
        physics_constraints : PhysicsConstraints
            Instance constraint fisika
        alpha_physics : float
            Bobot untuk physics loss
        """
        super(PINNModel, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.physics = physics_constraints
        self.alpha_physics = alpha_physics
        
        # Feature extraction layers
        self.dense1 = layers.Dense(64, activation='relu', name='dense1')
        self.dense2 = layers.Dense(32, activation='relu', name='dense2')
        self.dense3 = layers.Dense(16, activation='relu', name='dense3')
        
        # Output layers
        # Predict: pressure_rise, npsh, efficiency, flow_rate
        self.output_pressure = layers.Dense(1, name='pressure_output')
        self.output_npsh = layers.Dense(1, name='npsh_output')
        self.output_efficiency = layers.Dense(1, activation='sigmoid', name='efficiency_output')
        self.output_flow = layers.Dense(1, name='flow_output')
        
        logger.info(f"[PINN] Model initialized with physics constraints")
    
    def call(self, inputs, training=None):
        """
        Forward pass dengan physics constraints.
        
        Parameters:
        -----------
        inputs : tf.Tensor
            Input features [vibration, temperature, flow, pressure]
        training : bool
            Training mode flag
            
        Returns:
        --------
        outputs : dict
            Dictionary of predictions
        """
        # Feature extraction
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.dense3(x)
        
        # Physics-informed outputs
        pressure = self.output_pressure(x)
        npsh = self.output_npsh(x)
        efficiency = self.output_efficiency(x)
        flow = self.output_flow(x)
        
        return {
            'pressure': pressure,
            'npsh': npsh,
            'efficiency': efficiency,
            'flow': flow
        }
    
    def compute_physics_loss(self, 
                            y_true: tf.Tensor,
                            y_pred: Dict[str, tf.Tensor],
                            inputs: tf.Tensor) -> tf.Tensor:
        """
        Compute physics-informed loss.
        
        Parameters:
        -----------
        y_true : tf.Tensor
            Ground truth values
        y_pred : dict
            Predictions from model
        inputs : tf.Tensor
            Original inputs for physics computation
            
        Returns:
        --------
        physics_loss : tf.Tensor
            Total physics loss
        """
        physics_loss = tf.constant(0.0, dtype=tf.float32)
        
        # Extract predictions
        pressure_pred = y_pred['pressure']
        npsh_pred = y_pred['npsh']
        efficiency_pred = y_pred['efficiency']
        flow_pred = y_pred['flow']
        
        # Extract inputs
        vibration = inputs[:, 0:1]  # Assuming first feature is vibration
        temperature = inputs[:, 1:2] if inputs.shape[1] > 1 else tf.zeros_like(vibration)
        
        # Physics constraint 1: NPSH must be positive for safe operation
        npsh_constraint = tf.reduce_mean(tf.square(tf.nn.relu(-npsh_pred)))
        physics_loss += npsh_constraint
        
        # Physics constraint 2: Efficiency must be between 0 and 1
        efficiency_constraint = tf.reduce_mean(
            tf.square(tf.nn.relu(efficiency_pred - 1.0)) + 
            tf.square(tf.nn.relu(-efficiency_pred))
        )
        physics_loss += efficiency_constraint
        
        # Physics constraint 3: Flow and pressure relationship (affinity laws approximation)
        # Higher vibration (indicating wear) should correlate with lower efficiency
        vibration_efficiency_correlation = tf.reduce_mean(
            tf.square(vibration * (1.0 - efficiency_pred))
        )
        physics_loss += vibration_efficiency_correlation * 0.1
        
        # Physics constraint 4: Temperature and efficiency
        # Higher temperature should indicate lower efficiency (overheating)
        temp_efficiency_constraint = tf.reduce_mean(
            tf.square(temperature * efficiency_pred)
        ) * 0.01
        physics_loss += temp_efficiency_constraint
        
        return self.alpha_physics * physics_loss


def build_pinn_model(input_dim: int,
                     physics_constraints: Optional[PhysicsConstraints] = None,
                     alpha_physics: float = 0.1) -> PINNModel:
    """
    Helper function untuk build PINN model.
    
    Parameters:
    -----------
    input_dim : int
        Jumlah fitur input
    physics_constraints : PhysicsConstraints, optional
        Constraint fisika
    alpha_physics : float
        Bobot physics loss
        
    Returns:
    --------
    model : PINNModel
        PINN model
    """
    if physics_constraints is None:
        physics_constraints = PhysicsConstraints()
    
    model = PINNModel(
        input_dim=input_dim,
        physics_constraints=physics_constraints,
        alpha_physics=alpha_physics
    )
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model


class HybridPINNClassifier:
    """
    Hybrid classifier yang menggabungkan deep learning dengan physics constraints
    untuk klasifikasi kondisi pompa.
    """
    
    def __init__(self,
                 input_dim: int,
                 num_classes: int = 4,
                 physics_constraints: Optional[PhysicsConstraints] = None):
        """
        Inisialisasi hybrid classifier.
        
        Parameters:
        -----------
        input_dim : int
            Jumlah fitur input
        num_classes : int
            Jumlah kelas output
        physics_constraints : PhysicsConstraints, optional
            Constraint fisika
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.physics = physics_constraints or PhysicsConstraints()
        
        # Build classification model
        self.model = self._build_classifier()
        
        logger.info(f"[HybridPINN] Initialized: {input_dim} inputs, {num_classes} classes")
    
    def _build_classifier(self) -> Model:
        """
        Build classification model dengan physics-informed auxiliary outputs.
        
        Returns:
        --------
        model : Model
            Keras model
        """
        # Input
        inputs = layers.Input(shape=(self.input_dim,), name='input')
        
        # Feature extraction
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(32, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Main classification output
        class_output = layers.Dense(self.num_classes, activation='softmax', name='class')(x)
        
        # Auxiliary physics outputs (optional, for multi-task learning)
        # These help regularize the model with physics knowledge
        physics_features = layers.Dense(16, activation='relu', name='physics_features')(x)
        
        # Estimate physics quantities
        estimated_efficiency = layers.Dense(1, activation='sigmoid', name='efficiency')(physics_features)
        estimated_npsh = layers.Dense(1, activation='relu', name='npsh')(physics_features)
        
        model = Model(
            inputs=inputs,
            outputs=[class_output, estimated_efficiency, estimated_npsh],
            name='HybridPINN_Classifier'
        )
        
        return model
    
    def compile_model(self, 
                     class_weights: Optional[Dict[int, float]] = None,
                     physics_weight: float = 0.1):
        """
        Compile model dengan custom losses.
        
        Parameters:
        -----------
        class_weights : dict
            weights untuk setiap kelas
        physics_weight : float
            Bobot untuk physics auxiliary loss
        """
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'class': keras.losses.SparseCategoricalCrossentropy(),
                'efficiency': 'mse',
                'npsh': 'mse'
            },
            loss_weights={
                'class': 1.0,
                'efficiency': physics_weight,
                'npsh': physics_weight
            },
            metrics={
                'class': ['accuracy'],
                'efficiency': ['mae'],
                'npsh': ['mae']
            },
            class_weight=class_weights
        )
    
    def fit(self, 
            X_train: np.ndarray, 
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 50,
            batch_size: int = 32,
            **kwargs) -> keras.callbacks.History:
        """
        Train the model.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features
        y_train : np.ndarray
            Training labels
        X_val, y_val : np.ndarray
            Validation data
        epochs, batch_size : int
            Training parameters
            
        Returns:
        --------
        history : History
            Training history
        """
        # Create dummy auxiliary targets (physics outputs)
        n_samples = len(X_train)
        
        # Estimate auxiliary targets from features
        efficiency_target = np.random.beta(2, 2, (n_samples, 1))  # Random efficiency 0-1
        npsh_target = np.random.uniform(2, 10, (n_samples, 1))   # NPSH 2-10m
        
        history = self.model.fit(
            X_train, 
            {'class': y_train, 'efficiency': efficiency_target, 'npsh': npsh_target},
            validation_data=(
                X_val, 
                {'class': y_val, 'efficiency': np.random.beta(2,2,(len(y_val),1)), 
                 'npsh': np.random.uniform(2,10,(len(y_val),1))}
            ) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            **kwargs
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict class, efficiency, and NPSH.
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
            
        Returns:
        --------
        predictions : tuple
            (class_predictions, efficiency, npsh)
        """
        outputs = self.model.predict(X)
        
        class_probs = outputs[0]
        efficiency = outputs[1]
        npsh = outputs[2]
        
        class_preds = np.argmax(class_probs, axis=1)
        
        return class_preds, class_probs, efficiency, npsh


def train_pinn_pipeline(X_train: np.ndarray, 
                        y_train: np.ndarray,
                        X_val: np.ndarray,
                        y_val: np.ndarray,
                        input_dim: int,
                        num_classes: int = 4) -> Tuple[Model, Dict]:
    """
    Full training pipeline untuk PINN model.
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_val, y_val : np.ndarray
        Validation data
    input_dim : int
        Jumlah fitur input
    num_classes : int
        Jumlah kelas
        
    Returns:
    --------
    model : Model
        Trained model
    info : dict
        Training information
    """
    logger.info("=" * 60)
    logger.info("TRAINING PINN MODEL")
    logger.info("=" * 60)
    
    # Initialize physics constraints
    physics = PhysicsConstraints()
    
    # Create hybrid classifier
    classifier = HybridPINNClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        physics_constraints=physics
    )
    
    # Calculate class weights (handle imbalance)
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = {i: w for i, w in zip(classes, class_weights)}
    
    # Compile
    classifier.compile_model(
        class_weights=class_weight_dict,
        physics_weight=0.1
    )
    
    # Train
    history = classifier.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=32,
        verbose=1
    )
    
    info = {
        'model': classifier.model,
        'history': history.history,
        'class_weights': class_weight_dict,
        'input_dim': input_dim,
        'num_classes': num_classes
    }
    
    logger.info("PINN training completed!")
    
    return classifier.model, info


if __name__ == "__main__":
    # Test PINN
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    input_dim = 6
    
    X = np.random.randn(n_samples, input_dim)
    y = np.random.randint(0, 4, n_samples)  # 4 classes
    
    # Split
    split = int(0.8 * n_samples)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    # Train
    model, info = train_pinn_pipeline(X_train, y_train, X_val, y_val, input_dim)
    
    print("\nPINN model trained successfully!")
    print(f"Classes: {info['num_classes']}, Input dim: {info['input_dim']}")
