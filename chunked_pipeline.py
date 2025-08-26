#!/usr/bin/env python3
"""
CMI - Detect Behavior with Sensor Data
Chunked Processing Pipeline

This script processes the large dataset in manageable chunks:
1. Process data by subjects (clusters)
2. Extract features per cluster
3. Train models on aggregated features
4. Generate predictions efficiently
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
from sklearn.ensemble import RandomForestClassifier
import gc
from tqdm import tqdm

# Import our custom modules
from data.loader import CMIDataLoader
from features.engineer import SensorFeatureEngineer
from utils.helpers import (
    setup_logging, create_directories, load_config,
    create_submission_file, reduce_memory_usage
)

def process_subject_chunk(data_chunk, sensor_cols, feature_engineer, subject_id):
    """Process a single subject's data chunk."""
    print(f"  Processing subject {subject_id}: {data_chunk.shape}")
    
    # Extract basic statistical features for IMU data only
    imu_cols = sensor_cols['accelerometer'] + sensor_cols['rotation']
    
    # Calculate per-sequence features
    sequence_features = []
    
    for seq_id in data_chunk['sequence_id'].unique():
        seq_data = data_chunk[data_chunk['sequence_id'] == seq_id]
        
        if len(seq_data) == 0:
            continue
            
        # Basic statistical features for IMU
        features = {}
        features['sequence_id'] = seq_id
        features['subject'] = subject_id
        
        # Add gesture info if available
        if 'gesture' in seq_data.columns:
            features['gesture'] = seq_data['gesture'].iloc[0]
        
        # Calculate features for each IMU column
        for col in imu_cols:
            if col in seq_data.columns:
                values = seq_data[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_std'] = values.std()
                    features[f'{col}_min'] = values.min()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_range'] = values.max() - values.min()
                else:
                    features[f'{col}_mean'] = 0
                    features[f'{col}_std'] = 0
                    features[f'{col}_min'] = 0
                    features[f'{col}_max'] = 0
                    features[f'{col}_range'] = 0
        
        sequence_features.append(features)
    
    return pd.DataFrame(sequence_features)

def main():
    """Main chunked processing pipeline."""
    print("="*70)
    print("CMI - Detect Behavior with Sensor Data")
    print("Chunked Processing Pipeline")
    print("="*70)
    
    # Setup logging
    setup_logging(level='INFO', log_file='results/chunked_training.log')
    logger = logging.getLogger(__name__)
    
    # Create necessary directories
    create_directories('.', ['results', 'models'])
    
    # Initialize components
    logger.info("Initializing components...")
    data_loader = CMIDataLoader(data_path="data")
    feature_engineer = SensorFeatureEngineer()
    
    # Get sensor columns
    sensor_cols = data_loader.get_sensor_columns()
    logger.info(f"Sensor columns identified: {sum(len(cols) for cols in sensor_cols.values())} total")
    
    # Load training data in chunks by subject
    logger.info("Loading training data by subjects...")
    
    # Read just the subject and sequence info first
    train_subjects = pd.read_csv("data/train.csv", usecols=['subject', 'sequence_id', 'gesture'])
    unique_subjects = train_subjects['subject'].unique()
    logger.info(f"Found {len(unique_subjects)} subjects")
    
    # Process each subject separately
    all_features = []
    
    for subject_id in tqdm(unique_subjects[:10], desc="Processing subjects"):  # Start with first 10 subjects
        try:
            # Load data for this subject only
            subject_data = pd.read_csv("data/train.csv", 
                                     usecols=['subject', 'sequence_id', 'gesture', 'acc_x', 'acc_y', 'acc_z', 
                                             'rot_w', 'rot_x', 'rot_y', 'rot_z'])
            subject_data = subject_data[subject_data['subject'] == subject_id]
            
            # Reduce memory usage
            subject_data = reduce_memory_usage(subject_data)
            
            # Process this subject's data
            subject_features = process_subject_chunk(
                subject_data, sensor_cols, feature_engineer, subject_id
            )
            
            all_features.append(subject_features)
            
            # Clean up memory
            del subject_data
            gc.collect()
            
        except Exception as e:
            logger.error(f"Error processing subject {subject_id}: {str(e)}")
            continue
    
    # Combine all features
    logger.info("Combining features from all subjects...")
    combined_features = pd.concat(all_features, ignore_index=True)
    logger.info(f"Combined features shape: {combined_features.shape}")
    
    # Clean up memory
    del all_features
    gc.collect()
    
    # Prepare for training
    logger.info("Preparing for model training...")
    
    # Remove rows with missing gestures (test data)
    train_features = combined_features.dropna(subset=['gesture'])
    logger.info(f"Training features shape: {train_features.shape}")
    
    # Encode gestures
    gesture_encoder = LabelEncoder()
    y = gesture_encoder.fit_transform(train_features['gesture'])
    
    # Prepare feature matrix
    feature_cols = [col for col in train_features.columns 
                   if col not in ['sequence_id', 'subject', 'gesture']]
    X = train_features[feature_cols].fillna(0)
    
    logger.info(f"Final feature matrix: {X.shape}")
    logger.info(f"Target classes: {len(np.unique(y))}")
    
    # Split data
    logger.info("Splitting data for training...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train a simple Random Forest model
    logger.info("Training Random Forest model...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    rf_model.fit(X_train, y_train)
    
    # Evaluate
    train_score = rf_model.score(X_train, y_train)
    val_score = rf_model.score(X_val, y_val)
    
    logger.info(f"Training accuracy: {train_score:.4f}")
    logger.info(f"Validation accuracy: {val_score:.4f}")
    
    # Save model
    import joblib
    joblib.dump(rf_model, "models/chunked_rf_model.pkl")
    joblib.dump(gesture_encoder, "models/chunked_gesture_encoder.pkl")
    
    # Process test data
    logger.info("Processing test data...")
    
    # Load test data in chunks
    test_subjects = pd.read_csv("data/test.csv", usecols=['subject', 'sequence_id'])
    test_unique_subjects = test_subjects['subject'].unique()
    
    test_features = []
    
    for subject_id in tqdm(test_unique_subjects[:5], desc="Processing test subjects"):  # Start with first 5
        try:
            # Load test data for this subject
            subject_test_data = pd.read_csv("data/test.csv", 
                                          usecols=['subject', 'sequence_id', 'acc_x', 'acc_y', 'acc_z', 
                                                  'rot_w', 'rot_x', 'rot_y', 'rot_z'])
            subject_test_data = subject_test_data[subject_test_data['subject'] == subject_id]
            
            # Process test features
            subject_test_features = process_subject_chunk(
                subject_test_data, sensor_cols, feature_engineer, subject_id
            )
            
            test_features.append(subject_test_features)
            
        except Exception as e:
            logger.error(f"Error processing test subject {subject_id}: {str(e)}")
            continue
    
    # Combine test features
    combined_test_features = pd.concat(test_features, ignore_index=True)
    
    # Prepare test features
    test_feature_cols = [col for col in combined_test_features.columns 
                        if col not in ['sequence_id', 'subject']]
    X_test = combined_test_features[test_feature_cols].fillna(0)
    
    # Ensure same columns as training
    missing_cols = set(X.columns) - set(X_test.columns)
    for col in missing_cols:
        X_test[col] = 0
    X_test = X_test[X.columns]  # Reorder columns
    
    # Make predictions
    logger.info("Making predictions...")
    predictions = rf_model.predict(X_test)
    predicted_gestures = gesture_encoder.inverse_transform(predictions)
    
    # Create submission file
    submission_path = "results/chunked_submission.csv"
    create_submission_file(predicted_gestures, combined_test_features['sequence_id'], submission_path)
    
    # Print summary
    print("\n" + "="*70)
    print("🎉 CHUNKED PIPELINE COMPLETED!")
    print("="*70)
    print(f"📊 Model: Random Forest")
    print(f"🎯 Training Accuracy: {train_score:.4f}")
    print(f"🎯 Validation Accuracy: {val_score:.4f}")
    print(f"📁 Submission File: {submission_path}")
    print(f"📁 Model File: models/chunked_rf_model.pkl")
    print(f"📁 Log File: results/chunked_training.log")
    print("="*70)
    
    logger.info("Chunked pipeline completed successfully!")

if __name__ == "__main__":
    main()
