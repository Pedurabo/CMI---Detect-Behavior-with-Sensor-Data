#!/usr/bin/env python3
"""
CMI - Detect Behavior with Sensor Data
Efficient Main Training Pipeline

This script runs an optimized version of the pipeline focusing on:
1. Memory-efficient data processing
2. Key models (Random Forest, XGBoost, LightGBM)
3. Essential features only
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
import gc

# Import our custom modules
from data.loader import CMIDataLoader
from features.engineer import SensorFeatureEngineer
from models.trainer import CMIModelTrainer
from evaluation.metrics import CMIMetrics
from utils.helpers import (
    setup_logging, create_directories, load_config,
    create_submission_file, reduce_memory_usage
)

def main():
    """Main training pipeline with memory optimization."""
    print("="*70)
    print("CMI - Detect Behavior with Sensor Data")
    print("Efficient Training Pipeline")
    print("="*70)
    
    # Setup logging
    setup_logging(level='INFO', log_file='results/efficient_training.log')
    logger = logging.getLogger(__name__)
    
    # Create necessary directories
    create_directories('.', ['results', 'models'])
    
    # Load configuration
    config = load_config('configs/config.yaml')
    
    # Initialize components
    logger.info("Initializing components...")
    data_loader = CMIDataLoader(data_path=config['data']['train_path'].split('/')[0])
    feature_engineer = SensorFeatureEngineer()
    model_trainer = CMIModelTrainer(random_state=config['model']['random_state'])
    
    # Load training data with memory optimization
    logger.info("Loading training data...")
    try:
        train_data = data_loader.load_train_data()
        logger.info(f"Training data loaded: {train_data.shape}")
        
        # Reduce memory usage
        train_data = reduce_memory_usage(train_data)
        logger.info(f"Memory usage after optimization: {train_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
    except Exception as e:
        logger.error(f"Error loading training data: {str(e)}")
        return
    
    # Get sensor columns
    sensor_cols = data_loader.get_sensor_columns()
    logger.info(f"Sensor columns identified: {sum(len(cols) for cols in sensor_cols.values())} total")
    
    # Add gesture categories
    train_data = data_loader.add_gesture_category(train_data)
    
    # Prepare features (focus on essential ones for efficiency)
    logger.info("Extracting essential features...")
    try:
        # Extract only the most important features
        features_config = {
            'extract_statistical': True,
            'extract_frequency': False,  # Skip for efficiency
            'extract_imu_specific': True,
            'extract_thermopile': False,  # Skip for efficiency
            'extract_tof': False,  # Skip for efficiency
            'extract_cross_sensor': False  # Skip for efficiency
        }
        
        # Extract statistical features
        if features_config['extract_statistical']:
            train_features = feature_engineer.extract_statistical_features(train_data, 
                sensor_cols['accelerometer'] + sensor_cols['rotation'])
            logger.info(f"Statistical features extracted: {train_features.shape}")
        
        # Extract IMU-specific features
        if features_config['extract_imu_specific']:
            imu_features = feature_engineer.extract_imu_specific_features(train_data, 
                sensor_cols['accelerometer'] + sensor_cols['rotation'])
            train_features = pd.concat([train_features, imu_features], axis=1)
            logger.info(f"IMU features added: {train_features.shape}")
        
        # Clean up memory
        del train_data
        gc.collect()
        
    except Exception as e:
        logger.error(f"Error extracting features: {str(e)}")
        return
    
    # Prepare target variables
    logger.info("Preparing target variables...")
    gesture_encoder = LabelEncoder()
    y_gesture = gesture_encoder.fit_transform(train_features['gesture'])
    y_category = (train_features['gesture_category'] == 'BFRB').astype(int)
    
    # Remove non-feature columns
    feature_cols = [col for col in train_features.columns 
                   if col not in ['sequence_id', 'gesture', 'gesture_category', 'subject', 'orientation']]
    X = train_features[feature_cols]
    
    logger.info(f"Final feature matrix: {X.shape}")
    logger.info(f"Target variables: gesture={len(np.unique(y_gesture))}, category={len(np.unique(y_category))}")
    
    # Split data
    logger.info("Splitting data for training...")
    X_train, X_val, y_gesture_train, y_gesture_val, y_category_train, y_category_val = train_test_split(
        X, y_gesture, y_category, 
        test_size=config['model']['test_size'], 
        random_state=config['model']['random_state'],
        stratify=y_gesture
    )
    
    # Train models (focus on top 3 models)
    logger.info("Training models...")
    models_to_train = ['random_forest', 'xgboost', 'lightgbm']
    
    best_model = None
    best_score = 0
    
    for model_name in models_to_train:
        logger.info(f"Training {model_name}...")
        try:
            # Train for gesture classification
            results = model_trainer.train_single_model(
                model_name, X_train, y_gesture_train, X_val, y_gesture_val
            )
            
            logger.info(f"{model_name} - Gesture F1: {results['gesture_f1']:.4f}")
            
            # Store best model
            if results['gesture_f1'] > best_score:
                best_score = results['gesture_f1']
                best_model = results['model']
                best_model_name = model_name
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}")
            continue
    
    # Save best model
    if best_model is not None:
        logger.info(f"Saving best model: {best_model_name} (F1: {best_score:.4f})")
        model_trainer.save_model(best_model_name, f"models/best_{best_model_name}.pkl")
    
    # Load test data and make predictions
    logger.info("Loading test data...")
    try:
        test_data = data_loader.load_test_data()
        test_data = reduce_memory_usage(test_data)
        logger.info(f"Test data loaded: {test_data.shape}")
        
        # Extract features for test data
        if features_config['extract_statistical']:
            test_features = feature_engineer.extract_statistical_features(test_data, 
                sensor_cols['accelerometer'] + sensor_cols['rotation'])
        
        if features_config['extract_imu_specific']:
            imu_features = feature_engineer.extract_imu_specific_features(test_data, 
                sensor_cols['accelerometer'] + sensor_cols['rotation'])
            test_features = pd.concat([test_features, imu_features], axis=1)
        
        # Prepare test features
        test_feature_cols = [col for col in test_features.columns 
                           if col not in ['sequence_id', 'subject', 'orientation']]
        X_test = test_features[test_feature_cols]
        
        # Ensure same columns as training
        missing_cols = set(X.columns) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test[X.columns]  # Reorder columns
        
        logger.info(f"Test features prepared: {X_test.shape}")
        
    except Exception as e:
        logger.error(f"Error processing test data: {str(e)}")
        return
    
    # Make predictions
    logger.info("Making predictions...")
    try:
        predictions = best_model.predict(X_test)
        predicted_gestures = gesture_encoder.inverse_transform(predictions)
        
        # Create submission file
        submission_path = "results/efficient_submission.csv"
        create_submission_file(predicted_gestures, test_features['sequence_id'], submission_path)
        
        logger.info(f"Submission file created: {submission_path}")
        
    except Exception as e:
        logger.error(f"Error making predictions: {str(e)}")
        return
    
    # Print summary
    print("\n" + "="*70)
    print("🎉 EFFICIENT PIPELINE COMPLETED!")
    print("="*70)
    print(f"📊 Best Model: {best_model_name}")
    print(f"🎯 Best F1 Score: {best_score:.4f}")
    print(f"📁 Submission File: results/efficient_submission.csv")
    print(f"📁 Model File: models/best_{best_model_name}.pkl")
    print(f"📁 Log File: results/efficient_training.log")
    print("="*70)
    
    logger.info("Efficient pipeline completed successfully!")

if __name__ == "__main__":
    main()
