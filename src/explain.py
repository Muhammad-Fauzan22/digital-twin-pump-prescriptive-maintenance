"""
explain.py
==========
Explainable AI (XAI) module menggunakan SHAP untuk interpretasi model.
Menjelaskan prediksi model LSTM dan memberikan insight tentang fitur importance.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


@dataclass
class ExplanationResult:
    """Struktur hasil penjelasan."""
    prediction: str
    confidence: float
    feature_importance: Dict[str, float]
    shap_values: np.ndarray
    top_features: List[Tuple[str, float]]
    explanation_text: str


class SHAPExplainer:
    """
    SHAP-based explainer untuk model prediksi kondisi pompa.
    """
    
    def __init__(self, 
                 model: keras.Model,
                 feature_names: List[str],
                 class_names: List[str]):
        """
        Inisialisasi SHAP explainer.
        
        Parameters:
        -----------
        model : keras.Model
            Trained model
        feature_names : list
            Nama fitur
        class_names : list
            Nama kelas
        """
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        
        # Try to import shap
        try:
            import shap
            self.shap = shap
            self.shap_available = True
            logger.info("[XAI] SHAP available")
        except ImportError:
            self.shap_available = False
            logger.warning("[XAI] SHAP not available, using alternative methods")
        
        logger.info(f"[XAI] Explainer initialized: {len(feature_names)} features, {len(class_names)} classes")
    
    def create_background_dataset(self, 
                                X_train: np.ndarray, 
                                n_samples: int = 100) -> np.ndarray:
        """
        Create background dataset untuk SHAP values.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training data
        n_samples : int
            Number of background samples
            
        Returns:
        --------
        background : np.ndarray
            Background dataset
        """
        if not self.shap_available:
            return X_train[:n_samples]
        
        # Use k-means untuk select representative samples
        try:
            background = self.shap.kmeans(X_train, n_samples)
            return background
        except:
            return X_train[:n_samples]
    
    def explain_prediction(self, 
                         X: np.ndarray,
                         background: Optional[np.ndarray] = None) -> ExplanationResult:
        """
        Explain single prediction.
        
        Parameters:
        -----------
        X : np.ndarray
            Input sample (single sample)
        background : np.ndarray, optional
            Background dataset
            
        Returns:
        --------
        result : ExplanationResult
            Explanation
        """
        # Ensure 2D input
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        # Get prediction
        prediction = self.model.predict(X, verbose=0)[0]
        predicted_class = np.argmax(prediction)
        confidence = prediction[predicted_class]
        
        # Try SHAP explanation
        if self.shap_available and background is not None:
            try:
                # Use DeepExplainer for Keras
                explainer = self.shap.DeepExplainer(self.model, background)
                shap_values = explainer.shap_values(X)
                
                # Handle multi-output
                if isinstance(shap_values, list):
                    shap_values = shap_values[predicted_class][0]
                else:
                    shap_values = shap_values[0]
                    
            except Exception as e:
                logger.warning(f"[XAI] SHAP error: {e}, using fallback")
                shap_values = self._fallback_shap_values(X, prediction)
        else:
            # Fallback: use prediction probabilities
            shap_values = self._fallback_shap_values(X, prediction)
        
        # Calculate feature importance
        importance_dict = {}
        for i, name in enumerate(self.feature_names):
            importance_dict[name] = float(np.abs(shap_values[i]))
        
        # Sort by importance
        sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_importance[:5]  # Top 5
        
        # Generate explanation text
        explanation = self._generate_explanation(
            predicted_class, confidence, top_features
        )
        
        result = ExplanationResult(
            prediction=self.class_names[predicted_class],
            confidence=float(confidence),
            feature_importance=importance_dict,
            shap_values=shap_values,
            top_features=top_features,
            explanation_text=explanation
        )
        
        return result
    
    def _fallback_shap_values(self, 
                              X: np.ndarray, 
                              prediction: np.ndarray) -> np.ndarray:
        """
        Fallback method when SHAP is not available.
        Uses prediction probabilities as proxy.
        """
        # Use gradient-based approximation
        with tf.GradientTape() as tape:
            X_tensor = tf.Variable(X, dtype=tf.float32)
            output = self.model(X_tensor, training=False)
            
            # Use probability as importance
            importance = tf.reduce_max(output, axis=-1)
        
        gradients = tape.gradient(importance, X_tensor)
        
        if gradients is not None:
            return np.abs(gradients.numpy()[0])
        else:
            # Use prediction probabilities
            return np.abs(prediction) * np.ones(X.shape[1])
    
    def _generate_explanation(self, 
                            predicted_class: int,
                            confidence: float,
                            top_features: List[Tuple[str, float]]) -> str:
        """
        Generate human-readable explanation.
        """
        condition = self.class_names[predicted_class]
        
        # Generate explanation based on condition
        explanations = {
            'normal': (
                f"Kondisi pompa: NORMAL (confidence: {confidence:.1%})\n"
                f"Pompa beroperasi dalam kondisi optimal.\n\n"
                f"Fitur utama yang mendukung:\n"
            ),
            'pre_bearing': (
                f"Kondisi pompa: PRE-BEARING (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi degradasi bearing.\n\n"
                f"Fitur yang menunjukkan degradasi:\n"
            ),
            'pre_seal': (
                f"Kondisi pompa: PRE-SEAL (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi kebocoran seal.\n\n"
                f"Fitur yang menunjukkan kebocoran:\n"
            ),
            'pre_hydraulic': (
                f"Kondisi pompa: PRE-HYDRAULIC (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi kavitasi atau masalah hidraulik.\n\n"
                f"Fitur yang menunjukkan masalah:\n"
            ),
            'misalignment': (
                f"Kondisi pompa: MISALIGNMENT (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi misalignment poros.\n\n"
                f"Fitur yang menunjukkan misalignment:\n"
            ),
            'unbalance': (
                f"Kondisi pompa: UNBALANCE (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi unbalance rotor.\n\n"
                f"Fitur yang menunjukkan unbalance:\n"
            ),
            'looseness': (
                f"Kondisi pompa: LOOSENESS (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi komponen longgar.\n\n"
                f"Fitur yang menunjukkan looseness:\n"
            ),
            'gear_fault': (
                f"Kondisi pompa: GEAR FAULT (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi kerusakan gear.\n\n"
                f"Fitur yang menunjukkan kerusakan gear:\n"
            ),
            'crack': (
                f"Kondisi pompa: CRACK (confidence: {confidence:.1%})\n"
                f"Terdapat indikasi retak pada komponen.\n\n"
                f"Fitur yang menunjukkan retak:\n"
            )
        }
        
        # Get explanation or use default
        base_explanation = explanations.get(condition.lower(), 
            f"Kondisi pompa: {condition} (confidence: {confidence:.1%})\n\nFitur utama:\n")
        
        # Add feature importance
        for i, (feature, value) in enumerate(top_features, 1):
            base_explanation += f"  {i}. {feature}: {value:.4f}\n"
        
        # Add recommendation based on condition
        base_explanation += self._get_recommendation(condition)
        
        return base_explanation
    
    def _get_recommendation(self, condition: str) -> str:
        """Get recommendation based on condition."""
        recommendations = {
            'normal': "\n📊 REKOMENDASI: Pemeliharaan rutin normal. Lanjutkan pemantauan berkala.",
            'perbearing': "\n⚠️ REKOMENDASI: Rencanakan penggantian bearing dalam 1-2 minggu. Monitor vibrasi mingguan.",
            'pre_seal': "\n⚠️ REKOMENDASI: Periksa seal mekanis. Siapkan suku cadang untuk penggantian.",
            'pre_hydraulic': "\n⚠️ REKOMENDASI: Periksa kondisi hisap dan NPSH. Hindari operasi di zona kavitasi.",
            'misalignment': "\n🔧 REKOMENDASI: Lakukan alignment ulang poros pompa dan motor.",
            'unbalance': "\n🔧 REKOMENDASI: Periksa dan balance rotor impeller.",
            'looseness': "\n🔧 REKOMENDASI: Periksa dan kencangkan semua mounting komponen.",
            'gear_fault': "\n🔴 REKOMENDASI: Ganti gearbox atau komponen yang rusak. Inspeksi menyeluruh diperlukan.",
            'crack': "\n🔴 REKOMENDASI: Hentikan operasi segera! Inspeksi menyeluruh diperlukan."
        }
        
        return recommendations.get(condition.lower(), "\n📊 REKOMENDASI: Monitor kondisi secara berkala.")
    
    def explain_batch(self, 
                    X: np.ndarray,
                    background: Optional[np.ndarray] = None,
                    n_samples: int = 10) -> List[ExplanationResult]:
        """
        Explain multiple predictions.
        
        Parameters:
        -----------
        X : np.ndarray
            Input samples
        background : np.ndarray
            Background dataset
        n_samples : int
            Number of samples to explain
            
        Returns:
        --------
        results : list of ExplanationResult
            Explanations
        """
        results = []
        n = min(n_samples, len(X))
        
        logger.info(f"[XAI] Explaining {n} predictions...")
        
        for i in range(n):
            result = self.explain_prediction(X[i:i+1], background)
            results.append(result)
        
        return results
    
    def generate_feature_importance_report(self, 
                                         X: np.ndarray,
                                         y: np.ndarray) -> pd.DataFrame:
        """
        Generate overall feature importance report.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature data
        y : np.ndarray
            Labels
            
        Returns:
        --------
        report : pd.DataFrame
            Feature importance report
        """
        logger.info("[XAI] Generating feature importance report...")
        
        importance_dict = {name: [] for name in self.feature_names}
        
        # Use sampling untuk efficiency
        n_samples = min(100, len(X))
        indices = np.random.choice(len(X), n_samples, replace=False)
        
        for idx in indices:
            result = self.explain_prediction(X[idx:idx+1])
            for name, value in result.feature_importance.items():
                importance_dict[name].append(value)
        
        # Calculate statistics
        report_data = []
        for name in self.feature_names:
            values = importance_dict[name]
            report_data.append({
                'feature': name,
                'mean_importance': np.mean(values),
                'std_importance': np.std(values),
                'min_importance': np.min(values),
                'max_importance': np.max(values),
                'median_importance': np.median(values)
            })
        
        report = pd.DataFrame(report_data)
        report = report.sort_values('mean_importance', ascending=False)
        
        logger.info("[XAI] Feature importance report generated")
        
        return report
    
    def visualize_explanation(self, 
                            result: ExplanationResult,
                            save_path: Optional[str] = None):
        """
        Visualize explanation (bar chart of feature importance).
        
        Parameters:
        -----------
        result : ExplanationResult
            Explanation result
        save_path : str, optional
            Path to save figure
        """
        try:
            import matplotlib.pyplot as plt
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Sort by importance
            sorted_features = sorted(
                result.feature_importance.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            features = [f[0] for f in sorted_features]
            values = [f[1] for f in sorted_features]
            
            # Create bar chart
            colors = ['#ff6b6b' if v > 0.1 else '#ffd93d' if v > 0.05 else '#6bcb77' 
                     for v in values]
            
            ax.barh(features, values, color=colors)
            ax.set_xlabel('SHAP Value (|impact|)')
            ax.set_title(f"Feature Importance\nPrediction: {result.prediction} ({result.confidence:.1%})")
            ax.invert_yaxis()
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"[XAI] Visualization saved to: {save_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"[XAI] Visualization error: {e}")


def explain_model_predictions(model: keras.Model,
                           X: np.ndarray,
                           y_true: np.ndarray,
                           feature_names: List[str],
                           class_names: List[str],
                           save_path: Optional[str] = None) -> Dict:
    """
    Full explanation pipeline untuk model predictions.
    
    Parameters:
    -----------
    model : keras.Model
        Trained model
    X : np.ndarray
        Input data
    y_true : np.ndarray
        True labels
    feature_names : list
        Feature names
    class_names : list
        Class names
    save_path : str, optional
        Path to save results
        
    Returns:
    --------
    results : dict
        Explanation results
    """
    print("=" * 60)
    print("EXPLAINABLE AI (XAI) ANALYSIS")
    print("=" * 60)
    
    # Create explainer
    explainer = SHAPExplainer(model, feature_names, class_names)
    
    # Get predictions
    predictions = model.predict(X, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    # Accuracy
    accuracy = np.mean(y_pred == y_true)
    print(f"\nModel Accuracy: {accuracy:.2%}")
    
    # Explain random samples
    n_samples = min(10, len(X))
    sample_indices = np.random.choice(len(X), n_samples, replace=False)
    
    explanations = []
    for idx in sample_indices:
        result = explainer.explain_prediction(X[idx:idx+1])
        explanations.append(result)
        
        print(f"\n--- Sample {idx} ---")
        print(f"Prediction: {result.prediction} ({result.confidence:.1%})")
        print(f"Top features:")
        for feature, value in result.top_features:
            print(f"  {feature}: {value:.4f}")
    
    # Generate feature importance report
    report = explainer.generate_feature_importance_report(X, y_true)
    
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE RANKING")
    print("=" * 60)
    print(report.to_string(index=False))
    
    # Save results
    results = {
        'explanations': explanations,
        'feature_importance_report': report,
        'accuracy': accuracy
    }
    
    if save_path:
        import json
        # Save report
        report.to_csv(save_path.replace('.json', '_report.csv'), index=False)
        
        # Save explanations as text
        with open(save_path.replace('.json', '_explanations.txt'), 'w') as f:
            for i, exp in enumerate(explanations):
                f.write(f"\n=== Sample {i} ===\n")
                f.write(exp.explanation_text + "\n")
        
        logger.info(f"[XAI] Results saved to: {save_path}")
    
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create simple test
    print("Testing XAI module...")
    
    # Create dummy model
    model = keras.Sequential([
        keras.layers.Dense(64, activation='relu', input_shape=(6,)),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(4, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    
    # Test data
    X_test = np.random.randn(100, 6)
    y_test = np.random.randint(0, 4, 100)
    
    # Feature and class names
    features = ['vibration_rms', 'temperature', 'pressure', 'flow_rate', 'current', 'efficiency']
    classes = ['normal', 'perbearing', 'pre_seal', 'pre_hydraulic']
    
    # Explain
    results = explain_model_predictions(
        model, X_test, y_test,
        features, classes,
        save_path='output/explanation_results.json'
    )
    
    print("\nXAI analysis completed!")
