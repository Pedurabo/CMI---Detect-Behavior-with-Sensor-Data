#!/usr/bin/env python3
"""
CMI - Quick Sample Test
Fast validation with very small sample size
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def quick_sampled_test():
    """Quick test with small sample for validation."""
    print("🎯 Quick Sample Test - CMI Pipeline")
    print("="*50)
    
    # Load small sample of training data
    print("📚 Loading small sample of training data...")
    train_sample = pd.read_csv("data/train.csv", nrows=2000)  # Just 2000 rows
    print(f"✅ Training sample: {train_sample.shape}")
    
    # Check gesture distribution
    if 'gesture' in train_sample.columns:
        gesture_counts = train_sample['gesture'].value_counts()
        print(f"Gesture distribution:")
        for gesture, count in gesture_counts.items():
            print(f"  {gesture}: {count}")
    
    # Extract basic features
    print("🔧 Extracting basic features...")
    features = []
    sequences = train_sample['sequence_id'].unique()
    print(f"Processing {len(sequences)} sequences...")
    
    for seq_id in sequences:
        seq_data = train_sample[train_sample['sequence_id'] == seq_id]
        
        if len(seq_data) == 0:
            continue
        
        # Basic features
        feat = {
            'sequence_id': seq_id,
            'sequence_length': len(seq_data)
        }
        
        # Add gesture if available
        if 'gesture' in seq_data.columns:
            feat['gesture'] = seq_data['gesture'].iloc[0]
        
        # IMU features (basic)
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        
        for col in imu_cols:
            if col in seq_data.columns:
                values = seq_data[col].dropna()
                if len(values) > 0:
                    feat[f'{col}_mean'] = values.mean()
                    feat[f'{col}_std'] = values.std()
                    feat[f'{col}_min'] = values.min()
                    feat[f'{col}_max'] = values.max()
                else:
                    feat[f'{col}_mean'] = 0
                    feat[f'{col}_std'] = 0
                    feat[f'{col}_min'] = 0
                    feat[f'{col}_max'] = 0
        
        features.append(feat)
    
    # Convert to DataFrame
    feature_df = pd.DataFrame(features)
    print(f"✅ Features extracted: {feature_df.shape}")
    
    # Prepare training data
    if 'gesture' in feature_df.columns:
        train_features = feature_df.dropna(subset=['gesture'])
        
        if len(train_features) > 10:
            # Encode gestures
            gesture_encoder = LabelEncoder()
            y = gesture_encoder.fit_transform(train_features['gesture'])
            
            # Prepare feature matrix
            feature_cols = [col for col in train_features.columns 
                          if col not in ['sequence_id', 'gesture']]
            X = train_features[feature_cols].fillna(0)
            
            print(f"📊 Training matrix: {X.shape}, Classes: {len(np.unique(y))}")
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train simple model
            print("🤖 Training Random Forest...")
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X_train, y_train)
            
            # Evaluate
            train_score = model.score(X_train, y_train)
            val_score = model.score(X_val, y_val)
            
            print(f"📊 Results:")
            print(f"  Training accuracy: {train_score:.4f}")
            print(f"  Validation accuracy: {val_score:.4f}")
            
            # Test on small test sample
            print("\n🔮 Testing on small test sample...")
            test_sample = pd.read_csv("data/test.csv", nrows=500)  # Just 500 rows
            
            if len(test_sample) > 0:
                # Extract test features
                test_features = []
                test_sequences = test_sample['sequence_id'].unique()
                
                for seq_id in test_sequences:
                    seq_data = test_sample[test_sample['sequence_id'] == seq_id]
                    
                    feat = {'sequence_id': seq_id}
                    
                    for col in imu_cols:
                        if col in seq_data.columns:
                            values = seq_data[col].dropna()
                            if len(values) > 0:
                                feat[f'{col}_mean'] = values.mean()
                                feat[f'{col}_std'] = values.std()
                                feat[f'{col}_min'] = values.min()
                                feat[f'{col}_max'] = values.max()
                            else:
                                feat[f'{col}_mean'] = 0
                                feat[f'{col}_std'] = 0
                                feat[f'{col}_min'] = 0
                                feat[f'{col}_max'] = 0
                    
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
                    predicted_gestures = gesture_encoder.inverse_transform(predictions)
                    
                    print(f"✅ Made {len(predictions)} predictions")
                    print(f"Sample predictions: {predicted_gestures[:5]}")
                    
                    # Save small submission
                    submission = pd.DataFrame({
                        'sequence_id': test_df['sequence_id'],
                        'gesture': predicted_gestures
                    })
                    submission.to_csv('quick_test_submission.csv', index=False)
                    print("✅ Quick test submission saved as 'quick_test_submission.csv'")
        
        else:
            print("❌ Not enough training data with gestures")
    
    print("\n" + "="*50)
    print("🎉 QUICK SAMPLE TEST COMPLETED!")
    print("="*50)

if __name__ == "__main__":
    quick_sampled_test()
