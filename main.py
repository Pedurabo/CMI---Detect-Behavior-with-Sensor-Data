#!/usr/bin/env python3
"""
CMI - Detect Behavior with Sensor Data
Main Training Pipeline

This script orchestrates the entire pipeline for the CMI competition:
1. Data loading and exploration
2. Feature engineering
3. Model training and evaluation
4. Submission generation
"""

import sys
import os
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Import our custom modules
from src.data.loader import CMIDataLoader
from src.features.engineer import SensorFeatureEngineer
from src.models.trainer import CMIModelTrainer
from src.evaluation.metrics import CMIMetrics
from src.utils.helpers import (
    setup_logging, create_directories, load_config, 
    create_submission_file, reduce_memory_usage
)

def main():
    """Main training pipeline."""
    print("="*70)
    print("CMI - Detect Behavior with Sensor Data")
    print("Main Training Pipeline")
    print("="*70)
    
    # Load configuration
    try:
        config = load_config('configs/config.yaml')
        print("✓ Configuration loaded successfully")
    except FileNotFoundError:
        print("✗ Configuration file not found. Using default settings.")
        config = get_default_config()
    
    # Setup logging
    log_file = config.get('logging', {}).get('log_file', 'results/training.log')
    setup_logging(
        level=config.get('logging', {}).get('level', 'INFO'),
        log_file=log_file
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting CMI training pipeline")
    
    # Create necessary directories
    create_directories('.', ['results', 'models'])
    
    # Initialize components
    data_loader = CMIDataLoader(data_path=config['data']['train_path'].split('/')[0])
    feature_engineer = SensorFeatureEngineer()
    model_trainer = CMIModelTrainer(random_state=config['model']['random_state'])
    
    # Step 1: Load Data
    logger.info("Step 1: Loading data...")
    try:
        train_data = data_loader.load_train_data()
        test_data = data_loader.load_test_data()
        sample_submission = data_loader.load_sample_submission()
        
        logger.info(f"✓ Training data loaded: {train_data.shape}")
        logger.info(f"✓ Test data loaded: {test_data.shape}")
        logger.info(f"✓ Sample submission loaded: {sample_submission.shape}")
        
    except FileNotFoundError as e:
        logger.error(f"✗ Data files not found: {e}")
        print("Please download the competition data to the 'data' directory.")
        return
    
    # Initialize metrics with training data
    metrics = CMIMetrics(train_data)
    
    # Step 2: Data Preprocessing
    logger.info("Step 2: Data preprocessing...")
    
    # Add gesture categories
    train_data = data_loader.add_gesture_category(train_data)
    
    # Optimize memory usage if enabled
    if config.get('advanced', {}).get('optimize_memory', True):
        train_data = reduce_memory_usage(train_data)
        test_data = reduce_memory_usage(test_data)
    
    # Get sensor columns
    sensor_cols = data_loader.get_sensor_columns()
    logger.info(f"✓ Sensor columns identified: {sum(len(cols) for sensor_type, cols in sensor_cols.items() if sensor_type != 'metadata')}")
    
    # Step 3: Feature Engineering
    logger.info("Step 3: Feature engineering...")
    
    # Extract features for training data
    logger.info("Extracting features from training data...")
    train_features = feature_engineer.extract_all_features(train_data, sensor_cols)
    
    # Extract features for test data
    logger.info("Extracting features from test data...")
    test_features = feature_engineer.extract_all_features(test_data, sensor_cols)
    
    logger.info(f"✓ Training features extracted: {train_features.shape}")
    logger.info(f"✓ Test features extracted: {test_features.shape}")
    
    # Step 4: Prepare Training Data
    logger.info("Step 4: Preparing training data...")
    
    # Get target variable
    y = train_data['gesture']
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        train_features, y_encoded, 
        test_size=config['model']['test_size'],
        random_state=config['model']['random_state'],
        stratify=y_encoded
    )
    
    logger.info(f"✓ Training set: {X_train.shape}")
    logger.info(f"✓ Validation set: {X_val.shape}")
    
    # Step 5: Model Training
    logger.info("Step 5: Model training...")
    
    # Train all models
    models_to_train = config['model']['models_to_train']
    results = {}
    
    for model_name in models_to_train:
        try:
            logger.info(f"Training {model_name}...")
            result = model_trainer.train_single_model(
                model_name, X_train, y_train, X_val, y_val
            )
            results[model_name] = result
            
            # Save model
            model_path = f"models/{model_name}_model.pkl"
            model_trainer.save_model(model_name, model_path)
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}")
            continue
    
    # Step 6: Model Evaluation
    logger.info("Step 6: Model evaluation...")
    
    if results:
        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['final_score'])
        best_score = results[best_model_name]['final_score']
        
        logger.info(f"✓ Best model: {best_model_name} (Score: {best_score:.4f})")
        
        # Print all results
        logger.info("\nModel Comparison:")
        for model_name, result in sorted(results.items(), key=lambda x: x[1]['final_score'], reverse=True):
            logger.info(f"  {model_name}: {result['final_score']:.4f}")
        
        # Step 7: Generate Predictions
        logger.info("Step 7: Generating predictions...")
        
        # Make predictions on test set
        test_predictions = model_trainer.predict(best_model_name, test_features)
        
        # Convert back to original labels
        test_predictions_decoded = label_encoder.inverse_transform(test_predictions)
        
        # Validate predictions
        if metrics.validate_predictions(test_predictions_decoded.tolist()):
            logger.info("✓ Predictions validated successfully")
        else:
            logger.error("✗ Invalid predictions detected")
            return
        
        # Step 8: Create Submission
        logger.info("Step 8: Creating submission...")
        
        submission_path = config['submission']['submission_file']
        create_submission_file(
            predictions=test_predictions_decoded.tolist(),
            sequence_ids=test_data['sequence_id'].tolist(),
            output_path=submission_path
        )
        
        logger.info(f"✓ Submission created: {submission_path}")
        
        # Step 9: Cross-validation (optional)
        if config['evaluation']['use_cross_validation']:
            logger.info("Step 9: Cross-validation...")
            
            cv_result = model_trainer.cross_validate_model(
                best_model_name, train_features, y_encoded,
                cv_folds=config['evaluation']['cv_folds']
            )
            
            logger.info(f"✓ CV Score: {cv_result['mean_score']:.4f} (+/- {cv_result['std_score']:.4f})")
        
        # Step 10: Final Summary
        logger.info("Step 10: Final summary...")
        
        print("\n" + "="*70)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"Best Model: {best_model_name}")
        print(f"Best Score: {best_score:.4f}")
        print(f"Submission File: {submission_path}")
        print(f"Model File: models/{best_model_name}_model.pkl")
        print("="*70)
        
    else:
        logger.error("No models were trained successfully")
        return

def get_default_config():
    """Get default configuration if config file is not found."""
    return {
        'data': {
            'train_path': 'data/train.csv',
            'test_path': 'data/test.csv',
            'sample_submission_path': 'data/sample_submission.csv',
            'output_dir': 'results'
        },
        'model': {
            'models_to_train': ['random_forest', 'xgboost', 'lightgbm'],
            'test_size': 0.2,
            'random_state': 42,
            'cv_folds': 5
        },
        'evaluation': {
            'use_cross_validation': True,
            'cv_folds': 5
        },
        'submission': {
            'submission_file': 'results/submission.csv'
        },
        'logging': {
            'level': 'INFO',
            'log_file': 'results/training.log'
        },
        'advanced': {
            'optimize_memory': True
        }
    }

if __name__ == "__main__":
    main()
