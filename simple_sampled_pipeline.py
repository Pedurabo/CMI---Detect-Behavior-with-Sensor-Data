#!/usr/bin/env python3
"""
CMI - Simple Sampled Pipeline
Working version for quick validation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def simple_sampled_pipeline():
    """Simple sampled pipeline for CMI competition."""
    print("🎯 Simple Sampled Pipeline - CMI Competition")
    print("="*50)
    
    try:
        # Load larger sample of training data
        print("📚 Loading training data sample...")
        train_sample = pd.read_csv("data/train.csv", nrows=10000)  # 10000 rows
        print(f"✅ Training sample: {train_sample.shape}")
        
        # Check gesture distribution
        if 'gesture' in train_sample.columns:
            gesture_counts = train_sample['gesture'].value_counts()
            print(f"Gesture distribution:")
            for gesture, count in gesture_counts.head(10).items():
                print(f"  {gesture}: {count}")
        
        # Extract features
        print("🔧 Extracting features...")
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
            
            # IMU features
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
                # Filter gestures with at least 2 samples
                gesture_counts = train_features['gesture'].value_counts()
                valid_gestures = gesture_counts[gesture_counts >= 2].index
                train_features = train_features[train_features['gesture'].isin(valid_gestures)]
                
                print(f"✅ After filtering: {len(train_features)} samples, {len(valid_gestures)} gestures")
                
                if len(train_features) > 10:
                    # Encode gestures
                    gesture_encoder = LabelEncoder()
                    y = gesture_encoder.fit_transform(train_features['gesture'])
                    
                    # Prepare feature matrix
                    feature_cols = [col for col in train_features.columns 
                                  if col not in ['sequence_id', 'gesture']]
                    X = train_features[feature_cols].fillna(0)
                    
                    print(f"📊 Training matrix: {X.shape}, Classes: {len(np.unique(y))}")
                    
                    # Split data (without stratify if too few samples per class)
                    try:
                        X_train, X_val, y_train, y_val = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=y
                        )
                    except ValueError:
                        print("⚠️  Using random split (not stratified)")
                        X_train, X_val, y_train, y_val = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )
                    
                    # Train model
                    print("🤖 Training Random Forest...")
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)
                    
                    # Evaluate
                    train_score = model.score(X_train, y_train)
                    val_score = model.score(X_val, y_val)
                    
                    print(f"📊 Results:")
                    print(f"  Training accuracy: {train_score:.4f}")
                    print(f"  Validation accuracy: {val_score:.4f}")
                    
                    # Test on small test sample
                    print("\n🔮 Testing on test data...")
                    test_sample = pd.read_csv("data/test.csv", nrows=2000)  # 2000 rows
                    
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
                            
                            # Save submission
                            submission = pd.DataFrame({
                                'sequence_id': test_df['sequence_id'],
                                'gesture': predicted_gestures
                            })
                            submission.to_csv('simple_sampled_submission.csv', index=False)
                            print("✅ Submission saved as 'simple_sampled_submission.csv'")
                
                else:
                    print("❌ Not enough training data after filtering")
            
            else:
                print("❌ Not enough training data with gestures")
        
        print("\n" + "="*50)
        print("🎉 SIMPLE SAMPLED PIPELINE COMPLETED!")
        print("="*50)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Pipeline failed")

if __name__ == "__main__":
    simple_sampled_pipeline()
