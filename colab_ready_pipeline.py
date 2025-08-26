#!/usr/bin/env python3
"""
CMI - Cloud-Ready Pipeline for Google Colab/Kaggle
Optimized for cloud environments with GPU support and efficient data handling
"""

# Install required packages (run this cell first in Colab)
# !pip install xgboost lightgbm catboost tsfresh pyts

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# GPU detection and setup
import torch
if torch.cuda.is_available():
    print("🚀 GPU detected! Using CUDA acceleration")
    device = torch.device('cuda')
else:
    print("💻 Using CPU")
    device = torch.device('cpu')

class CloudCMIPipeline:
    """Cloud-optimized pipeline for CMI competition."""
    
    def __init__(self, data_path="data"):
        self.data_path = data_path
        self.models = {}
        self.encoders = {}
        
    def load_data_chunked(self, chunk_size=10000):
        """Load data in chunks to handle large files."""
        print("📊 Loading data in chunks...")
        
        # Load training data in chunks
        train_chunks = []
        for chunk in pd.read_csv(f"{self.data_path}/train.csv", chunksize=chunk_size):
            train_chunks.append(chunk)
            if len(train_chunks) >= 5:  # Load first 5 chunks (50k rows)
                break
        
        train_data = pd.concat(train_chunks, ignore_index=True)
        print(f"✅ Training data loaded: {train_data.shape}")
        
        # Load test data
        test_data = pd.read_csv(f"{self.data_path}/test.csv")
        print(f"✅ Test data loaded: {test_data.shape}")
        
        return train_data, test_data
    
    def extract_imu_features(self, data):
        """Extract features from IMU data only."""
        print("🔧 Extracting IMU features...")
        
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        available_imu = [col for col in imu_cols if col in data.columns]
        
        features = []
        sequences = data['sequence_id'].unique()
        
        for seq_id in tqdm(sequences, desc="Processing sequences"):
            seq_data = data[data['sequence_id'] == seq_id]
            
            if len(seq_data) == 0:
                continue
            
            # Basic sequence info
            feat = {
                'sequence_id': seq_id,
                'sequence_length': len(seq_data)
            }
            
            # Add gesture if available
            if 'gesture' in seq_data.columns:
                feat['gesture'] = seq_data['gesture'].iloc[0]
            
            # IMU statistical features
            for col in available_imu:
                values = seq_data[col].dropna()
                if len(values) > 0:
                    feat[f'{col}_mean'] = values.mean()
                    feat[f'{col}_std'] = values.std()
                    feat[f'{col}_min'] = values.min()
                    feat[f'{col}_max'] = values.max()
                    feat[f'{col}_range'] = values.max() - values.min()
                    feat[f'{col}_median'] = values.median()
                    feat[f'{col}_skew'] = values.skew()
                    feat[f'{col}_kurt'] = values.kurtosis()
                else:
                    feat[f'{col}_mean'] = 0
                    feat[f'{col}_std'] = 0
                    feat[f'{col}_min'] = 0
                    feat[f'{col}_max'] = 0
                    feat[f'{col}_range'] = 0
                    feat[f'{col}_median'] = 0
                    feat[f'{col}_skew'] = 0
                    feat[f'{col}_kurt'] = 0
            
            # Cross-sensor features
            if all(col in available_imu for col in ['acc_x', 'acc_y', 'acc_z']):
                acc_magnitude = np.sqrt(
                    seq_data['acc_x']**2 + seq_data['acc_y']**2 + seq_data['acc_z']**2
                ).dropna()
                if len(acc_magnitude) > 0:
                    feat['acc_magnitude_mean'] = acc_magnitude.mean()
                    feat['acc_magnitude_std'] = acc_magnitude.std()
                else:
                    feat['acc_magnitude_mean'] = 0
                    feat['acc_magnitude_std'] = 0
            
            features.append(feat)
        
        return pd.DataFrame(features)
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models with GPU acceleration."""
        print("🤖 Training models...")
        
        models = {}
        scores = {}
        
        # Random Forest
        print("  Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        models['rf'] = rf
        scores['rf'] = rf.score(X_val, y_val)
        
        # XGBoost with GPU
        print("  Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            tree_method='gpu_hist' if torch.cuda.is_available() else 'hist',
            gpu_id=0 if torch.cuda.is_available() else None
        )
        xgb_model.fit(X_train, y_train)
        models['xgb'] = xgb_model
        scores['xgb'] = xgb_model.score(X_val, y_val)
        
        # LightGBM with GPU
        print("  Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            device='gpu' if torch.cuda.is_available() else 'cpu'
        )
        lgb_model.fit(X_train, y_train)
        models['lgb'] = lgb_model
        scores['lgb'] = lgb_model.score(X_val, y_val)
        
        # Print results
        for model_name, score in scores.items():
            print(f"    {model_name.upper()}: {score:.4f}")
        
        return models, scores
    
    def create_ensemble(self, models, X_test):
        """Create ensemble predictions."""
        predictions = {}
        for name, model in models.items():
            predictions[name] = model.predict(X_test)
        
        # Simple voting
        ensemble_pred = []
        for i in range(len(X_test)):
            votes = [predictions[name][i] for name in models.keys()]
            ensemble_pred.append(max(set(votes), key=votes.count))
        
        return np.array(ensemble_pred)
    
    def run_pipeline(self):
        """Run the complete cloud pipeline."""
        print("🚀 Starting Cloud CMI Pipeline")
        print("="*50)
        
        # Load data
        train_data, test_data = self.load_data_chunked()
        
        # Extract features
        train_features = self.extract_imu_features(train_data)
        test_features = self.extract_imu_features(test_data)
        
        print(f"✅ Features extracted - Train: {train_features.shape}, Test: {test_features.shape}")
        
        # Prepare training data
        train_features = train_features.dropna(subset=['gesture'])
        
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
        
        # Train models
        models, scores = self.train_models(X_train, y_train, X_val, y_val)
        
        # Prepare test features
        test_feature_cols = [col for col in test_features.columns 
                           if col not in ['sequence_id']]
        X_test = test_features[test_feature_cols].fillna(0)
        
        # Ensure same columns
        missing_cols = set(X.columns) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test[X.columns]
        
        # Make predictions
        print("🔮 Making predictions...")
        best_model_name = max(scores, key=scores.get)
        best_model = models[best_model_name]
        
        predictions = best_model.predict(X_test)
        predicted_gestures = gesture_encoder.inverse_transform(predictions)
        
        # Create submission
        submission = pd.DataFrame({
            'sequence_id': test_features['sequence_id'],
            'gesture': predicted_gestures
        })
        
        submission.to_csv('submission.csv', index=False)
        print("✅ Submission saved as 'submission.csv'")
        
        # Print summary
        print("\n" + "="*50)
        print("🎉 CLOUD PIPELINE COMPLETED!")
        print("="*50)
        print(f"🏆 Best Model: {best_model_name.upper()}")
        print(f"🎯 Best Score: {scores[best_model_name]:.4f}")
        print(f"📁 Submission: submission.csv")
        print("="*50)
        
        return submission, models, scores

# Run the pipeline
if __name__ == "__main__":
    from tqdm import tqdm
    
    pipeline = CloudCMIPipeline()
    submission, models, scores = pipeline.run_pipeline()
