"""
domain_adaptation.py
====================
Modul untuk domain adaptation menggunakan CORAL (CORrelation ALignment)
dan MMD (Maximum Mean Discrepancy) untuk mengatasi perbedaan distribusi
antara dataset publik dan data lokal pompa.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Tuple, Dict, Optional
import logging
from scipy.linalg import sqrtm

# No local imports in this module - only external dependencies


logger = logging.getLogger(__name__)


def coral_loss(source_features: tf.Tensor, 
               target_features: tf.Tensor) -> tf.Tensor:
    """
    Calculate CORAL (CORrelation ALignment) loss.
    
    CORAL aligns the second-order statistics (covariance) of source and target
    features to minimize domain shift.
    
    Formula: L_CORAL = (1/4d²) * ||C_S - C_T||²_F
    where C_S, C_T are covariance matrices and ||.||_F is Frobenius norm.
    
    Parameters:
    -----------
    source_features : tf.Tensor
        Features from source domain (public dataset)
    target_features : tf.Tensor
        Features from target domain (local pump data)
        
    Returns:
    --------
    loss : tf.Tensor
        CORAL loss value
    """
    # Get dimensions
    d = tf.cast(tf.shape(source_features)[1], tf.float32)
    
    # Calculate covariance matrices
    # Subtract mean
    source_mean = tf.reduce_mean(source_features, axis=0, keepdims=True)
    target_mean = tf.reduce_mean(target_features, axis=0, keepdims=True)
    
    source_centered = source_features - source_mean
    target_centered = target_features - target_mean
    
    # Covariance: (X^T X) / (n-1)
    source_cov = tf.matmul(source_centered, source_centered, transpose_a=True) / \
                 (tf.cast(tf.shape(source_features)[0], tf.float32) - 1)
    target_cov = tf.matmul(target_centered, target_centered, transpose_a=True) / \
                 (tf.cast(tf.shape(target_features)[0], tf.float32) - 1)
    
    # Frobenius norm squared: sum of squared differences
    diff = source_cov - target_cov
    loss = tf.reduce_sum(tf.square(diff)) / (4.0 * d * d)
    
    return loss


def mmd_loss(source_features: tf.Tensor,
             target_features: tf.Tensor,
             kernel: str = 'rbf',
             bandwidth: float = 1.0) -> tf.Tensor:
    """
    Calculate MMD (Maximum Mean Discrepancy) loss.
    
    MMD measures the distance between mean embeddings of source and target
    distributions in a reproducing kernel Hilbert space (RKHS).
    
    Parameters:
    -----------
    source_features : tf.Tensor
        Features from source domain
    target_features : tf.Tensor
        Features from target domain
    kernel : str
        Kernel type ('rbf' or 'linear')
    bandwidth : float
        Bandwidth for RBF kernel
        
    Returns:
    --------
    loss : tf.Tensor
        MMD loss value
    """
    def gaussian_kernel(x, y, bandwidth):
        """Compute RBF kernel between x and y."""
        x_norm = tf.reduce_sum(tf.square(x), axis=1, keepdims=True)
        y_norm = tf.reduce_sum(tf.square(y), axis=1, keepdims=True)
        
        # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x,y>
        squared_dist = x_norm + tf.transpose(y_norm) - 2.0 * tf.matmul(x, y, transpose_b=True)
        
        return tf.exp(-squared_dist / (2.0 * bandwidth * bandwidth))
    
    # Compute kernel matrices
    if kernel == 'rbf':
        K_ss = gaussian_kernel(source_features, source_features, bandwidth)
        K_tt = gaussian_kernel(target_features, target_features, bandwidth)
        K_st = gaussian_kernel(source_features, target_features, bandwidth)
    else:  # linear kernel
        K_ss = tf.matmul(source_features, source_features, transpose_b=True)
        K_tt = tf.matmul(target_features, target_features, transpose_b=True)
        K_st = tf.matmul(source_features, target_features, transpose_b=True)
    
    # MMD^2 = E[K(x,x')] + E[K(y,y')] - 2*E[K(x,y)]
    n_source = tf.cast(tf.shape(source_features)[0], tf.float32)
    n_target = tf.cast(tf.shape(target_features)[0], tf.float32)
    
    # Remove diagonal for unbiased estimate
    K_ss_nodiag = K_ss * (1.0 - tf.eye(tf.shape(K_ss)[0]))
    K_tt_nodiag = K_tt * (1.0 - tf.eye(tf.shape(K_tt)[0]))
    
    loss = tf.reduce_sum(K_ss_nodiag) / (n_source * (n_source - 1.0)) + \
           tf.reduce_sum(K_tt_nodiag) / (n_target * (n_target - 1.0)) - \
           2.0 * tf.reduce_sum(K_st) / (n_source * n_target)
    
    return tf.maximum(loss, 0.0)  # MMD is always non-negative


class DomainAdaptationLayer(layers.Layer):
    """
    Custom Keras layer for domain adaptation.
    Can be inserted into model to learn domain-invariant features.
    """
    
    def __init__(self, adaptation_method: str = 'coral', 
                 lambda_da: float = 1.0, **kwargs):
        """
        Initialize domain adaptation layer.
        
        Parameters:
        -----------
        adaptation_method : str
            'coral', 'mmd', or 'none'
        lambda_da : float
            Weight for domain adaptation loss
        """
        super(DomainAdaptationLayer, self).__init__(**kwargs)
        self.adaptation_method = adaptation_method
        self.lambda_da = lambda_da
        
    def call(self, inputs, training=None):
        """
        Forward pass. In training mode, also compute DA loss.
        
        Parameters:
        -----------
        inputs : tuple
            (source_features, target_features) if training
            features if inference
        training : bool
            Whether in training mode
            
        Returns:
        --------
        outputs : tf.Tensor
            Features (unchanged, DA is side effect)
        """
        if training and isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            source_features, target_features = inputs
            
            # Compute domain adaptation loss
            if self.adaptation_method == 'coral':
                da_loss = coral_loss(source_features, target_features)
            elif self.adaptation_method == 'mmd':
                da_loss = mmd_loss(source_features, target_features)
            else:
                da_loss = 0.0
            
            # Add loss to model
            self.add_loss(self.lambda_da * da_loss)
            
            # Return source features as main output
            return source_features
        else:
            # Inference mode or single input
            return inputs[0] if isinstance(inputs, (list, tuple)) else inputs
    
    def get_config(self):
        config = super(DomainAdaptationLayer, self).get_config()
        config.update({
            'adaptation_method': self.adaptation_method,
            'lambda_da': self.lambda_da,
        })
        return config


def align_distributions_coral(source_data: np.ndarray, 
                              target_data: np.ndarray) -> np.ndarray:
    """
    Align target data distribution to source using CORAL.
    
    This is a preprocessing step that transforms target data to have
    similar covariance structure as source data.
    
    Parameters:
    -----------
    source_data : np.ndarray
        Source domain data (n_samples, n_features)
    target_data : np.ndarray
        Target domain data (m_samples, n_features)
        
    Returns:
    --------
    aligned_target : np.ndarray
        Target data with aligned distribution
    """
    logger.info("Aligning distributions using CORAL...")
    
    # Compute covariance matrices
    source_cov = np.cov(source_data, rowvar=False)
    target_cov = np.cov(target_data, rowvar=False)
    
    # Add small regularization for numerical stability
    reg = 1e-5
    source_cov += np.eye(source_cov.shape[0]) * reg
    target_cov += np.eye(target_cov.shape[0]) * reg
    
    # Compute whitening and coloring transforms
    # C_S = A A^T, C_T = B B^T
    # Transform: X_T' = X_T @ B^-1 @ A
    
    try:
        # Compute matrix square roots
        source_sqrt = sqrtm(source_cov).real
        target_sqrt_inv = np.linalg.inv(sqrtm(target_cov).real)
        
        # Alignment matrix
        alignment_matrix = target_sqrt_inv @ source_sqrt
        
        # Transform target data
        target_mean = np.mean(target_data, axis=0)
        target_centered = target_data - target_mean
        aligned_target = target_centered @ alignment_matrix + np.mean(source_data, axis=0)
        
        logger.info("Distribution alignment completed")
        return aligned_target
        
    except Exception as e:
        logger.warning(f"CORAL alignment failed: {str(e)}. Returning original data.")
        return target_data


def compute_domain_similarity(source_features: np.ndarray,
                              target_features: np.ndarray) -> Dict[str, float]:
    """
    Compute similarity metrics between source and target domains.
    
    Parameters:
    -----------
    source_features : np.ndarray
        Source domain features
    target_features : np.ndarray
        Target domain features
        
    Returns:
    --------
    metrics : dict
        Dictionary of similarity metrics
    """
    # Mean difference
    source_mean = np.mean(source_features, axis=0)
    target_mean = np.mean(target_features, axis=0)
    mean_diff = np.linalg.norm(source_mean - target_mean)
    
    # Covariance difference (Frobenius norm)
    source_cov = np.cov(source_features, rowvar=False)
    target_cov = np.cov(target_features, rowvar=False)
    cov_diff = np.linalg.norm(source_cov - target_cov, 'fro')
    
    # MMD estimate (linear kernel)
    mmd = np.mean(source_features, axis=0) - np.mean(target_features, axis=0)
    mmd_linear = np.dot(mmd, mmd)
    
    metrics = {
        'mean_difference': float(mean_diff),
        'covariance_difference': float(cov_diff),
        'mmd_linear': float(mmd_linear),
        'domain_shift_severity': 'high' if mean_diff > 10 else 'medium' if mean_diff > 5 else 'low'
    }
    
    return metrics


class DomainAdversarialNetwork(Model):
    """
    Domain Adversarial Neural Network (DANN) for domain adaptation.
    Uses gradient reversal layer to learn domain-invariant features.
    """
    
    def __init__(self, 
                 feature_extractor: Model,
                 label_classifier: Model,
                 domain_classifier: Model,
                 lambda_grl: float = 1.0,
                 **kwargs):
        """
        Initialize DANN.
        
        Parameters:
        -----------
        feature_extractor : Model
            Model untuk ekstraksi fitur
        label_classifier : Model
            Classifier untuk label (fault type)
        domain_classifier : Model
            Classifier untuk domain (source/target)
        lambda_grl : float
            Weight for gradient reversal
        """
        super(DomainAdversarialNetwork, self).__init__(**kwargs)
        self.feature_extractor = feature_extractor
        self.label_classifier = label_classifier
        self.domain_classifier = domain_classifier
        self.lambda_grl = lambda_grl
        
    def call(self, inputs, training=None):
        """
        Forward pass.
        
        Parameters:
        -----------
        inputs : tuple
            (data, domain_labels) where domain_labels=0 for source, 1 for target
        training : bool
            Training mode flag
            
        Returns:
        --------
        label_output : tf.Tensor
            Predicted labels
        domain_output : tf.Tensor
            Predicted domains
        """
        if isinstance(inputs, (list, tuple)):
            data, domain_labels = inputs
        else:
            data = inputs
            domain_labels = None
        
        # Extract features
        features = self.feature_extractor(data, training=training)
        
        # Label prediction
        label_output = self.label_classifier(features, training=training)
        
        # Domain prediction (with gradient reversal in training)
        if training and domain_labels is not None:
            # Gradient reversal: multiply gradients by -lambda during backprop
            reversed_features = GradientReversalLayer(self.lambda_grl)(features)
            domain_output = self.domain_classifier(reversed_features, training=training)
        else:
            domain_output = self.domain_classifier(features, training=training)
        
        return label_output, domain_output
    
    def compile(self, optimizer, label_loss_fn, domain_loss_fn, metrics=None):
        """
        Compile model with separate losses for label and domain.
        """
        super(DomainAdversarialNetwork, self).compile()
        self.optimizer = optimizer
        self.label_loss_fn = label_loss_fn
        self.domain_loss_fn = domain_loss_fn
        self.metrics_list = metrics or []
        
    def train_step(self, data):
        """
        Custom training step for DANN.
        """
        # Unpack data: (source_data, source_labels), (target_data, _)
        (source_x, source_y), (target_x, _) = data
        
        batch_size = tf.shape(source_x)[0]
        
        # Create domain labels: 0 for source, 1 for target
        source_domain = tf.zeros((batch_size, 1))
        target_domain = tf.ones((batch_size, 1))
        
        with tf.GradientTape() as tape:
            # Forward pass on source
            source_features = self.feature_extractor(source_x, training=True)
            source_label_pred = self.label_classifier(source_features, training=True)
            
            # Forward pass on target (for domain classification)
            target_features = self.feature_extractor(target_x, training=True)
            
            # Domain classification with gradient reversal
            all_features = tf.concat([source_features, target_features], axis=0)
            all_domains = tf.concat([source_domain, target_domain], axis=0)
            
            reversed_features = GradientReversalLayer(self.lambda_grl)(all_features)
            domain_pred = self.domain_classifier(reversed_features, training=True)
            
            # Compute losses
            label_loss = self.label_loss_fn(source_y, source_label_pred)
            domain_loss = self.domain_loss_fn(all_domains, domain_pred)
            
            total_loss = label_loss + domain_loss
        
        # Compute gradients and update
        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        # Update metrics
        for metric in self.metrics_list:
            metric.update_state(source_y, source_label_pred)
        
        return {
            'loss': total_loss,
            'label_loss': label_loss,
            'domain_loss': domain_loss
        }


class GradientReversalLayer(layers.Layer):
    """
    Gradient Reversal Layer for Domain Adversarial Training.
    Forward: identity
    Backward: multiply gradient by -lambda
    """
    
    def __init__(self, lambda_grl: float = 1.0, **kwargs):
        super(GradientReversalLayer, self).__init__(**kwargs)
        self.lambda_grl = lambda_grl
    
    @tf.custom_gradient
    def call(self, x):
        def grad(dy):
            return -self.lambda_grl * dy
        return x, grad
    
    def get_config(self):
        config = super(GradientReversalLayer, self).get_config()
        config.update({'lambda_grl': self.lambda_grl})
        return config


def apply_domain_adaptation(
    source_data: np.ndarray,
    target_data: np.ndarray,
    method: str = 'coral'
) -> Tuple[np.ndarray, Dict]:
    """
    Apply domain adaptation to align target data with source.
    
    Parameters:
    -----------
    source_data : np.ndarray
        Source domain data
    target_data : np.ndarray
        Target domain data to be adapted
    method : str
        'coral', 'subspace_alignment', or 'none'
        
    Returns:
    --------
    adapted_target : np.ndarray
        Adapted target data
    info : dict
        Information about adaptation
    """
    logger.info(f"Applying domain adaptation: {method}")
    
    # Compute initial similarity
    initial_metrics = compute_domain_similarity(source_data, target_data)
    logger.info(f"Initial domain shift: {initial_metrics['domain_shift_severity']}")
    
    if method == 'coral':
        adapted_target = align_distributions_coral(source_data, target_data)
    elif method == 'none':
        adapted_target = target_data
    else:
        logger.warning(f"Unknown method: {method}. No adaptation applied.")
        adapted_target = target_data
    
    # Compute final similarity
    final_metrics = compute_domain_similarity(source_data, adapted_target)
    
    info = {
        'method': method,
        'initial_metrics': initial_metrics,
        'final_metrics': final_metrics,
        'improvement': {
            'mean_diff_reduction': initial_metrics['mean_difference'] - final_metrics['mean_difference'],
            'cov_diff_reduction': initial_metrics['covariance_difference'] - final_metrics['covariance_difference']
        }
    }
    
    logger.info(f"Domain adaptation completed. Mean diff reduced by: {info['improvement']['mean_diff_reduction']:.4f}")
    
    return adapted_target, info


if __name__ == "__main__":
    # Test domain adaptation
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic source and target data with different distributions
    np.random.seed(42)
    source_data = np.random.randn(1000, 10) * 2 + 5
    target_data = np.random.randn(1000, 10) * 1.5 + 2  # Different mean and std
    
    print("Before adaptation:")
    print(f"  Source mean: {np.mean(source_data):.2f}, std: {np.std(source_data):.2f}")
    print(f"  Target mean: {np.mean(target_data):.2f}, std: {np.std(target_data):.2f}")
    
    # Apply CORAL
    adapted_target, info = apply_domain_adaptation(source_data, target_data, 'coral')
    
    print("\nAfter adaptation:")
    print(f"  Source mean: {np.mean(source_data):.2f}, std: {np.std(source_data):.2f}")
    print(f"  Adapted target mean: {np.mean(adapted_target):.2f}, std: {np.std(adapted_target):.2f}")
    print(f"\nDomain shift severity: {info['final_metrics']['domain_shift_severity']}")
