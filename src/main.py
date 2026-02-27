#!/usr/bin/env python3
"""
main.py
=======
Main orchestrator untuk Digital Twin Prescriptive Maintenance System v2.0.
Mendukung: Pre-training, fine-tuning, federated learning, dan full pipeline.
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from .config import (
        PUMP_CONFIG,
        SENSOR_CONFIG,
        LSTM_CONFIG,
        PRETRAIN_CONFIG,
        FEDERATED_CONFIG,
        OUTPUT_DIR,
        MODELS_DIR,
        print_config
    )
    from .utils import setup_logging, ensure_dir

    # Import modules
    from .data_generator import generate_all_sensor_data, generate_hybrid_data
    from .dataset_loader import DatasetLoader
    from .pretrain import run_pretraining_pipeline
    from .transfer_learning import run_transfer_learning_pipeline
    from .federated import run_federated_simulation
    from .lstm_model import main_training_pipeline
    from .dynamic_fmea import main_fmea_analysis
    from .visualization import visualize_pump_condition
except ImportError:
    from src.config import (
        PUMP_CONFIG,
        SENSOR_CONFIG,
        LSTM_CONFIG,
        PRETRAIN_CONFIG,
        FEDERATED_CONFIG,
        OUTPUT_DIR,
        MODELS_DIR,
        print_config
    )
    from src.utils import setup_logging, ensure_dir

    # Import modules
    from src.data_generator import generate_all_sensor_data, generate_hybrid_data
    from src.dataset_loader import DatasetLoader
    from src.pretrain import run_pretraining_pipeline
    from src.transfer_learning import run_transfer_learning_pipeline
    from src.federated import run_federated_simulation
    from src.lstm_model import main_training_pipeline
    from src.dynamic_fmea import main_fmea_analysis
    from src.visualization import visualize_pump_condition


# Setup logging
logger = logging.getLogger(__name__)


def step_generate_data(args):
    """
    Step 1: Generate synthetic sensor data.
    """
    logger.info("=" * 80)
    logger.info("STEP 1: GENERATE SYNTHETIC DATA")
    logger.info("=" * 80)
    
    if args.use_hybrid:
        logger.info("Generating HYBRID data (synthetic + public)...")
        df = generate_hybrid_data(
            output_file=str(OUTPUT_DIR / 'sensor_data.csv'),
            num_samples=args.num_samples
        )
    else:
        logger.info("Generating PURE SYNTHETIC data...")
        df = generate_all_sensor_data(
            output_file=str(OUTPUT_DIR / 'sensor_data.csv'),
            duration_per_condition=args.duration_per_condition
        )
    
    logger.info(f"Data generation completed: {len(df)} samples")
    return True


def step_pretrain(args):
    """
    Step 2: Pre-train model on public datasets.
    """
    if not PRETRAIN_CONFIG['enabled']:
        logger.info("Pre-training disabled in config")
        return True
    
    logger.info("=" * 80)
    logger.info("STEP 2: PRE-TRAINING ON PUBLIC DATASETS")
    logger.info("=" * 80)
    
    model, info = run_pretraining_pipeline(
        dataset_names=PRETRAIN_CONFIG['datasets']
    )
    
    if model is None:
        logger.error("Pre-training failed!")
        return False
    
    logger.info(f"Pre-training completed!")
    logger.info(f"Model saved to: {info['model_path']}")
    logger.info(f"Validation accuracy: {info.get('final_val_accuracy', 'N/A')}")
    
    return True


def step_finetune(args):
    """
    Step 3: Fine-tune model on local pump data.
    """
    logger.info("=" * 80)
    logger.info("STEP 3: FINE-TUNING ON LOCAL DATA")
    logger.info("=" * 80)
    
    # Check if pre-trained model exists
    pretrained_path = PRETRAIN_CONFIG['model_save_path']
    use_pretrained = os.path.exists(pretrained_path) and args.use_pretrained
    
    if use_pretrained:
        logger.info(f"Using pre-trained model: {pretrained_path}")
    else:
        logger.info("Training from scratch (no pre-trained model)")
    
    model, info = run_transfer_learning_pipeline(
        local_csv=str(OUTPUT_DIR / 'sensor_data.csv'),
        pretrained_path=pretrained_path if use_pretrained else None,
        progressive=args.progressive_unfreeze
    )
    
    if model is None:
        logger.error("Fine-tuning failed!")
        return False
    
    logger.info(f"Fine-tuning completed!")
    logger.info(f"Test accuracy: {info['final_val_accuracy']:.4f}")
    
    return True


def step_train_full(args):
    """
    Alternative Step 2+3: Full training pipeline (no pre-training).
    """
    logger.info("=" * 80)
    logger.info("STEP: FULL TRAINING PIPELINE")
    logger.info("=" * 80)
    
    model, info = main_training_pipeline(
        data_path=str(OUTPUT_DIR / 'sensor_data.csv'),
        model_type=args.model_type,
        use_pretrained=False
    )
    
    if model is None:
        logger.error("Training failed!")
        return False
    
    logger.info(f"Training completed!")
    logger.info(f"Test accuracy: {info['test_accuracy']:.4f}")
    
    return True


def step_federated(args):
    """
    Step: Federated learning simulation.
    """
    if not FEDERATED_CONFIG['enabled']:
        logger.info("Federated learning disabled in config")
        return True
    
    logger.info("=" * 80)
    logger.info("STEP: FEDERATED LEARNING")
    logger.info("=" * 80)
    
    # Load data
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from utils import create_sequences
    
    df = pd.read_csv(OUTPUT_DIR / 'sensor_data.csv')
    
    # Preprocess
    feature_cols = SENSOR_CONFIG['features']
    target_col = 'condition'
    
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    
    X, y_seq = create_sequences(X_scaled, y, LSTM_CONFIG['lookback'])
    
    # Run federated simulation
    results = run_federated_simulation(
        X, y_seq,
        num_clients=FEDERATED_CONFIG['num_clients'],
        num_rounds=FEDERATED_CONFIG['rounds'],
        input_shape=(X.shape[1], X.shape[2]),
        num_classes=len(label_encoder.classes_)
    )
    
    logger.info("Federated learning completed!")
    
    return True


def step_simulate(args):
    """
    Step 4: Real-time simulation dengan prediksi dan FMEA.
    """
    logger.info("=" * 80)
    logger.info("STEP 4: REAL-TIME SIMULATION")
    logger.info("=" * 80)
    
    import pandas as pd
    from lstm_model import load_model, predict_condition
    from dynamic_fmea import DynamicFMEA
    import joblib
    
    # Load model
    model = load_model(str(MODELS_DIR / 'lstm_model.h5'))
    if model is None:
        logger.error("Model not found!")
        return False
    
    # Load preprocessing
    try:
        scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
        label_encoder = joblib.load(MODELS_DIR / 'label_encoder.pkl')
    except:
        logger.error("Preprocessing objects not found!")
        return False
    
    # Load data
    df = pd.read_csv(OUTPUT_DIR / 'sensor_data.csv')
    
    # Simulate real-time prediction
    fmea = DynamicFMEA()
    
    # Take last window
    lookback = LSTM_CONFIG['lookback']
    latest_data = df.iloc[-lookback:]
    
    # Prepare input
    X_input = latest_data[SENSOR_CONFIG['features']].values
    X_scaled = scaler.transform(X_input)
    X_seq = np.expand_dims(X_scaled, axis=0)
    
    # Predict
    condition, probabilities = predict_condition(model, X_seq, label_encoder)
    
    # Get vibration RMS
    vibration_rms = latest_data['vibration_rms'].values[-1]
    
    # Calculate FMEA
    prob_fail = probabilities.max()
    result = fmea.analyze_condition(condition, prob_fail, vibration_rms)
    
    logger.info(f"Predicted condition: {condition}")
    logger.info(f"Probability: {prob_fail:.3f}")
    logger.info(f"RPN: {result.rpn:.1f} ({result.risk_level})")
    logger.info(f"Recommendation: {result.recommendation}")
    
    # Visualize if requested
    if args.visualize:
        visualize_pump_condition(
            condition=condition,
            probabilities=probabilities,
            rpn=result.rpn,
            risk_level=result.risk_level,
            recommendation=result.recommendation,
            step_file=str(OUTPUT_DIR / 'pump_assembly.stp'),
            show=True
        )
    
    return True


def step_full_pipeline(args):
    """
    Run full pipeline: data generation → pre-training → fine-tuning → simulation.
    """
    logger.info("=" * 80)
    logger.info("FULL PIPELINE EXECUTION")
    logger.info("=" * 80)
    
    success = True
    
    # Step 1: Generate data
    if not step_generate_data(args):
        success = False
    
    # Step 2: Pre-train (if enabled)
    if success and PRETRAIN_CONFIG['enabled'] and args.use_pretrained:
        if not step_pretrain(args):
            logger.warning("Pre-training failed, continuing with scratch training")
    
    # Step 3: Fine-tune / Train
    if success:
        if args.use_pretrained and os.path.exists(PRETRAIN_CONFIG['model_save_path']):
            if not step_finetune(args):
                success = False
        else:
            if not step_train_full(args):
                success = False
    
    # Step 4: Simulate
    if success and args.simulate:
        if not step_simulate(args):
            success = False
    
    return success


def main():
    """
    Main entry point.
    """
    parser = argparse.ArgumentParser(
        description='Digital Twin Prescriptive Maintenance System v2.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate data only
  python main.py --mode generate
  
  # Pre-train on public datasets
  python main.py --mode pretrain
  
  # Fine-tune on local data
  python main.py --mode finetune
  
  # Full pipeline
  python main.py --mode full --use-pretrained --simulate --visualize
  
  # Federated learning
  python main.py --mode federated
  
  # Quick test
  python main.py --mode test
        """
    )
    
    parser.add_argument('--mode', type=str, default='full',
                       choices=['generate', 'pretrain', 'finetune', 'train', 
                               'federated', 'simulate', 'full', 'test'],
                       help='Execution mode')
    
    parser.add_argument('--use-pretrained', action='store_true',
                       help='Use pre-trained model for fine-tuning')
    
    parser.add_argument('--use-hybrid', action='store_true',
                       help='Use hybrid data (synthetic + public)')
    
    parser.add_argument('--progressive-unfreeze', action='store_true',
                       help='Use progressive unfreezing for fine-tuning')
    
    parser.add_argument('--model-type', type=str, default='lstm',
                       choices=['lstm', 'attention', 'cnn_lstm'],
                       help='Model architecture')
    
    parser.add_argument('--num-samples', type=int, default=10000,
                       help='Number of samples for hybrid data generation')
    
    parser.add_argument('--duration-per-condition', type=float, default=3600.0,
                       help='Duration per condition in seconds')
    
    parser.add_argument('--simulate', action='store_true',
                       help='Run real-time simulation after training')
    
    parser.add_argument('--visualize', action='store_true',
                       help='Show 3D visualization')
    
    parser.add_argument('--config', action='store_true',
                       help='Print configuration and exit')
    
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level=getattr(logging, args.log_level))
    
    # Print config if requested
    if args.config:
        print_config()
        return 0
    
    # Execute based on mode
    logger.info("=" * 80)
    logger.info("DIGITAL TWIN PREScriptive MAINTENANCE SYSTEM v2.0")
    logger.info("=" * 80)
    logger.info(f"Pump: {PUMP_CONFIG['name']} - {PUMP_CONFIG['type']}")
    logger.info(f"Mode: {args.mode}")
    logger.info("=" * 80)
    
    success = False
    
    try:
        if args.mode == 'generate':
            success = step_generate_data(args)
        
        elif args.mode == 'pretrain':
            success = step_pretrain(args)
        
        elif args.mode == 'finetune':
            success = step_finetune(args)
        
        elif args.mode == 'train':
            success = step_train_full(args)
        
        elif args.mode == 'federated':
            success = step_federated(args)
        
        elif args.mode == 'simulate':
            success = step_simulate(args)
        
        elif args.mode == 'full':
            success = step_full_pipeline(args)
        
        elif args.mode == 'test':
            # Quick test
            logger.info("Running quick test...")
            success = step_generate_data(args)
            if success:
                success = step_train_full(args)
        
    except Exception as e:
        logger.exception(f"Error in {args.mode} mode: {str(e)}")
        success = False
    
    # Final status
    logger.info("=" * 80)
    if success:
        logger.info("EXECUTION COMPLETED SUCCESSFULLY")
    else:
        logger.error("EXECUTION FAILED")
    logger.info("=" * 80)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
