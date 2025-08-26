#!/usr/bin/env python3
"""
CMI - Detect Behavior with Sensor Data
Quick Test Script

This script processes a very small sample to test our approach:
1. Load only first 1000 rows
2. Extract basic features
3. Train a simple model
4. Generate sample predictions
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def main():
    """Quick test with small data sample."""
    print("="*60)
    print("CMI - Quick Test with Small Sample")
    print("="*60)
    
    # Load small sample of training data
    print("Loading small sample of training data...")
    train_sample = pd.read_csv("data/train.csv", nrows=1000)
    print(f"Sample shape: {train_sample.shape}")
    
    # Check what columns we have
    print(f"Columns: {list(train_sample.columns[:10])}...")
    
    # Get IMU columns
    imu_cols = [col for col in train_sample.columns if col.startswith(('acc_', 'rot_'))]
    print(f"IMU columns: {len(imu_cols)}")
    
    # Check if we have gesture column
    if 'gesture' in train_sample.columns:
        gestures = train_sample['gesture'].unique()
        print(f"Gestures in sample: {len(gestures)}")
        print(f"Sample gestures: {gestures[:5]}")
    
    # Extract simple features
    print("Extracting simple features...")
    features = []
    
    for seq_id in train_sample['sequence_id'].unique():
        seq_data = train_sample[train_sample['sequence_id'] == seq_id]
        
        if len(seq_data) == 0:
            continue
        
        # Basic features
        feature_dict = {
            'sequence_id': seq_id,
            'gesture': seq_data['gesture'].iloc[0] if 'gesture' in seq_data.columns else 'unknown'
        }
        
        # Add IMU features
        for col in imu_cols:
            if col in seq_data.columns:
                values = seq_data[col].dropna()
                if len(values) > 0:
                    feature_dict[f'{col}_mean'] = values.mean()
                    feature_dict[f'{col}_std'] = values.std()
                else:
                    feature_dict[f'{col}_mean'] = 0
                    feature_dict[f'{col}_std'] = 0
        
        features.append(feature_dict)
    
    # Convert to DataFrame
    feature_df = pd.DataFrame(features)
    print(f"Feature DataFrame shape: {feature_df.shape}")
    
    # Prepare for training
    if 'gesture' in feature_df.columns and len(feature_df) > 10:
        print("Preparing for training...")
        
        # Remove rows without gestures
        train_features = feature_df.dropna(subset=['gesture'])
        
        if len(train_features) > 5:
            # Encode gestures
            encoder = LabelEncoder()
            y = encoder.fit_transform(train_features['gesture'])
            
            # Prepare feature matrix
            feature_cols = [col for col in train_features.columns 
                          if col not in ['sequence_id', 'gesture']]
            X = train_features[feature_cols].fillna(0)
            
            print(f"Training matrix: {X.shape}")
            print(f"Target classes: {len(np.unique(y))}")
            
            # Split and train
            if len(X) > 10:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.3, random_state=42
                )
                
                # Train simple model
                model = RandomForestClassifier(n_estimators=50, random_state=42)
                model.fit(X_train, y_train)
                
                # Evaluate
                train_score = model.score(X_train, y_train)
                val_score = model.score(X_val, y_val)
                
                print(f"Training accuracy: {train_score:.4f}")
                print(f"Validation accuracy: {val_score:.4f}")
                
                # Test on small test sample
                print("Testing on small test sample...")
                test_sample = pd.read_csv("data/test.csv", nrows=100)
                
                if len(test_sample) > 0:
                    # Extract test features
                    test_features = []
                    for seq_id in test_sample['sequence_id'].unique():
                        seq_data = test_sample[test_sample['sequence_id'] == seq_id]
                        
                        feature_dict = {'sequence_id': seq_id}
                        
                        for col in imu_cols:
                            if col in seq_data.columns:
                                values = seq_data[col].dropna()
                                if len(values) > 0:
                                    feature_dict[f'{col}_mean'] = values.mean()
                                    feature_dict[f'{col}_std'] = values.std()
                                else:
                                    feature_dict[f'{col}_mean'] = 0
                                    feature_dict[f'{col}_std'] = 0
                        
                        test_features.append(feature_dict)
                    
                    test_df = pd.DataFrame(test_features)
                    
                    if len(test_df) > 0:
                        # Prepare test features
                        test_feature_cols = [col for col in test_df.columns 
                                           if col not in ['sequence_id']]
                        X_test = test_df[test_feature_cols].fillna(0)
                        
                        # Ensure same columns
                        missing_cols = set(X.columns) - set(X_test.columns)
                        for col in missing_cols:
                            X_test[col] = 0
                        X_test = X_test[X.columns]
                        
                        # Make predictions
                        predictions = model.predict(X_test)
                        predicted_gestures = encoder.inverse_transform(predictions)
                        
                        print(f"Made predictions for {len(predictions)} test sequences")
                        print(f"Sample predictions: {predicted_gestures[:5]}")
                        
                        # Save sample submission
                        submission_df = pd.DataFrame({
                            'sequence_id': test_df['sequence_id'],
                            'gesture': predicted_gestures
                        })
                        submission_df.to_csv("results/quick_test_submission.csv", index=False)
                        print("Sample submission saved to results/quick_test_submission.csv")
    
    print("\n" + "="*60)
    print("🎉 Quick test completed!")
    print("="*60)

if __name__ == "__main__":
    main()
