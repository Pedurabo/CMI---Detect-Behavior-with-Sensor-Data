#!/usr/bin/env python3
"""
CMI - Minimal Pipeline
Process data in very small chunks for quick results
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*50)
    print("CMI - Minimal Pipeline")
    print("="*50)
    
    # Load just a tiny sample
    print("Loading tiny sample...")
    train_tiny = pd.read_csv("data/train.csv", nrows=500)
    print(f"Tiny sample: {train_tiny.shape}")
    
    # Check what we have
    print(f"Columns: {list(train_tiny.columns[:5])}")
    
    # Get IMU data only
    imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
    available_imu = [col for col in imu_cols if col in train_tiny.columns]
    print(f"Available IMU: {available_imu}")
    
    # Simple feature extraction per sequence
    print("Extracting features...")
    sequences = train_tiny['sequence_id'].unique()
    print(f"Sequences: {len(sequences)}")
    
    features = []
    for seq_id in sequences[:20]:  # Just first 20 sequences
        seq_data = train_tiny[train_tiny['sequence_id'] == seq_id]
        
        if len(seq_data) == 0:
            continue
        
        # Basic features
        feat = {
            'sequence_id': seq_id,
            'gesture': seq_data['gesture'].iloc[0] if 'gesture' in seq_data.columns else 'unknown'
        }
        
        # IMU features
        for col in available_imu:
            values = seq_data[col].dropna()
            if len(values) > 0:
                feat[f'{col}_mean'] = values.mean()
                feat[f'{col}_std'] = values.std()
            else:
                feat[f'{col}_mean'] = 0
                feat[f'{col}_std'] = 0
        
        features.append(feat)
    
    # Convert to DataFrame
    feature_df = pd.DataFrame(features)
    print(f"Features: {feature_df.shape}")
    
    # Train if we have enough data
    if len(feature_df) > 5 and 'gesture' in feature_df.columns:
        print("Training model...")
        
        # Prepare data
        train_data = feature_df.dropna(subset=['gesture'])
        
        if len(train_data) > 3:
            # Encode gestures
            encoder = LabelEncoder()
            y = encoder.fit_transform(train_data['gesture'])
            
            # Features
            feature_cols = [col for col in train_data.columns 
                          if col not in ['sequence_id', 'gesture']]
            X = train_data[feature_cols].fillna(0)
            
            print(f"Training: {X.shape}, classes: {len(np.unique(y))}")
            
            # Train simple model
            model = RandomForestClassifier(n_estimators=10, random_state=42)
            model.fit(X, y)
            
            # Test on training data
            train_score = model.score(X, y)
            print(f"Training accuracy: {train_score:.3f}")
            
            # Test on small test sample
            print("Testing on test data...")
            test_tiny = pd.read_csv("data/test.csv", nrows=100)
            
            if len(test_tiny) > 0:
                # Extract test features
                test_features = []
                test_sequences = test_tiny['sequence_id'].unique()[:10]  # Just 10 sequences
                
                for seq_id in test_sequences:
                    seq_data = test_tiny[test_tiny['sequence_id'] == seq_id]
                    
                    feat = {'sequence_id': seq_id}
                    
                    for col in available_imu:
                        if col in seq_data.columns:
                            values = seq_data[col].dropna()
                            if len(values) > 0:
                                feat[f'{col}_mean'] = values.mean()
                                feat[f'{col}_std'] = values.std()
                            else:
                                feat[f'{col}_mean'] = 0
                                feat[f'{col}_std'] = 0
                    
                    test_features.append(feat)
                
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
                    
                    # Predict
                    predictions = model.predict(X_test)
                    predicted_gestures = encoder.inverse_transform(predictions)
                    
                    print(f"Predictions: {len(predictions)}")
                    print(f"Sample: {predicted_gestures[:3]}")
                    
                    # Save
                    submission = pd.DataFrame({
                        'sequence_id': test_df['sequence_id'],
                        'gesture': predicted_gestures
                    })
                    submission.to_csv("results/minimal_submission.csv", index=False)
                    print("Saved: results/minimal_submission.csv")
    
    print("\n" + "="*50)
    print("✅ Minimal pipeline completed!")
    print("="*50)

if __name__ == "__main__":
    main()
