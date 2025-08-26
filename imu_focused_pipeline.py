#!/usr/bin/env python3
"""
CMI - IMU-Focused Pipeline
Concentrates only on IMU data (accelerometer and rotation) for efficient processing
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class IMUFocusedPipeline:
    """IMU-focused pipeline for CMI competition."""
    
    def __init__(self, sample_size=5000):
        self.sample_size = sample_size
        self.scaler = StandardScaler()
        self.models = {}
        
    def load_imu_data_only(self, data_file):
        """Load only IMU-related columns to reduce memory usage."""
        print("📊 Loading IMU data only...")
        
        # Define IMU columns
        imu_cols = ['sequence_id', 'subject', 'gesture', 'orientation', 'behavior',
                   'acc_x', 'acc_y', 'acc_z', 
                   'rot_w', 'rot_x', 'rot_y', 'rot_z']
        
        # Load only IMU columns
        data = pd.read_csv(data_file, usecols=imu_cols)
        print(f"✅ IMU data loaded: {data.shape}")
        
        return data
    
    def extract_imu_features(self, data):
        """Extract comprehensive IMU features."""
        print("🔧 Extracting IMU features...")
        
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        features = []
        
        sequences = data['sequence_id'].unique()
        print(f"Processing {len(sequences)} sequences...")
        
        for seq_id in sequences:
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
            
            # Accelerometer features
            acc_cols = ['acc_x', 'acc_y', 'acc_z']
            for col in acc_cols:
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
                    feat[f'{col}_q25'] = values.quantile(0.25)
                    feat[f'{col}_q75'] = values.quantile(0.75)
                    feat[f'{col}_iqr'] = values.quantile(0.75) - values.quantile(0.25)
                    feat[f'{col}_zero_crossings'] = np.sum(np.diff(np.signbit(values - values.mean())))
                else:
                    feat[f'{col}_mean'] = 0
                    feat[f'{col}_std'] = 0
                    feat[f'{col}_min'] = 0
                    feat[f'{col}_max'] = 0
                    feat[f'{col}_range'] = 0
                    feat[f'{col}_median'] = 0
                    feat[f'{col}_skew'] = 0
                    feat[f'{col}_kurt'] = 0
                    feat[f'{col}_q25'] = 0
                    feat[f'{col}_q75'] = 0
                    feat[f'{col}_iqr'] = 0
                    feat[f'{col}_zero_crossings'] = 0
            
            # Rotation features
            rot_cols = ['rot_w', 'rot_x', 'rot_y', 'rot_z']
            for col in rot_cols:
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
                    feat[f'{col}_q25'] = values.quantile(0.25)
                    feat[f'{col}_q75'] = values.quantile(0.75)
                    feat[f'{col}_iqr'] = values.quantile(0.75) - values.quantile(0.25)
                else:
                    feat[f'{col}_mean'] = 0
                    feat[f'{col}_std'] = 0
                    feat[f'{col}_min'] = 0
                    feat[f'{col}_max'] = 0
                    feat[f'{col}_range'] = 0
                    feat[f'{col}_median'] = 0
                    feat[f'{col}_skew'] = 0
                    feat[f'{col}_kurt'] = 0
                    feat[f'{col}_q25'] = 0
                    feat[f'{col}_q75'] = 0
                    feat[f'{col}_iqr'] = 0
            
            # Cross-sensor features
            if all(col in seq_data.columns for col in acc_cols):
                # Acceleration magnitude
                acc_magnitude = np.sqrt(
                    seq_data['acc_x']**2 + seq_data['acc_y']**2 + seq_data['acc_z']**2
                ).dropna()
                if len(acc_magnitude) > 0:
                    feat['acc_magnitude_mean'] = acc_magnitude.mean()
                    feat['acc_magnitude_std'] = acc_magnitude.std()
                    feat['acc_magnitude_min'] = acc_magnitude.min()
                    feat['acc_magnitude_max'] = acc_magnitude.max()
                    feat['acc_magnitude_range'] = acc_magnitude.max() - acc_magnitude.min()
                    feat['acc_magnitude_median'] = acc_magnitude.median()
                    feat['acc_magnitude_skew'] = acc_magnitude.skew()
                    feat['acc_magnitude_kurt'] = acc_magnitude.kurtosis()
                else:
                    feat['acc_magnitude_mean'] = 0
                    feat['acc_magnitude_std'] = 0
                    feat['acc_magnitude_min'] = 0
                    feat['acc_magnitude_max'] = 0
                    feat['acc_magnitude_range'] = 0
                    feat['acc_magnitude_median'] = 0
                    feat['acc_magnitude_skew'] = 0
                    feat['acc_magnitude_kurt'] = 0
            
            # Rotation magnitude (if applicable)
            if all(col in seq_data.columns for col in rot_cols):
                rot_magnitude = np.sqrt(
                    seq_data['rot_w']**2 + seq_data['rot_x']**2 + seq_data['rot_y']**2 + seq_data['rot_z']**2
                ).dropna()
                if len(rot_magnitude) > 0:
                    feat['rot_magnitude_mean'] = rot_magnitude.mean()
                    feat['rot_magnitude_std'] = rot_magnitude.std()
                    feat['rot_magnitude_min'] = rot_magnitude.min()
                    feat['rot_magnitude_max'] = rot_magnitude.max()
                else:
                    feat['rot_magnitude_mean'] = 0
                    feat['rot_magnitude_std'] = 0
                    feat['rot_magnitude_min'] = 0
                    feat['rot_magnitude_max'] = 0
            
            # Correlation features
            if len(seq_data) > 10:
                # Acceleration correlations
                acc_data = seq_data[acc_cols].dropna()
                if len(acc_data) > 5:
                    corr_matrix = acc_data.corr()
                    feat['acc_xy_corr'] = corr_matrix.loc['acc_x', 'acc_y']
                    feat['acc_xz_corr'] = corr_matrix.loc['acc_x', 'acc_z']
                    feat['acc_yz_corr'] = corr_matrix.loc['acc_y', 'acc_z']
                else:
                    feat['acc_xy_corr'] = 0
                    feat['acc_xz_corr'] = 0
                    feat['acc_yz_corr'] = 0
                
                # Rotation correlations
                rot_data = seq_data[rot_cols].dropna()
                if len(rot_data) > 5:
                    corr_matrix = rot_data.corr()
                    feat['rot_wx_corr'] = corr_matrix.loc['rot_w', 'rot_x']
                    feat['rot_wy_corr'] = corr_matrix.loc['rot_w', 'rot_y']
                    feat['rot_wz_corr'] = corr_matrix.loc['rot_w', 'rot_z']
                    feat['rot_xy_corr'] = corr_matrix.loc['rot_x', 'rot_y']
                    feat['rot_xz_corr'] = corr_matrix.loc['rot_x', 'rot_z']
                    feat['rot_yz_corr'] = corr_matrix.loc['rot_y', 'rot_z']
                else:
                    feat['rot_wx_corr'] = 0
                    feat['rot_wy_corr'] = 0
                    feat['rot_wz_corr'] = 0
                    feat['rot_xy_corr'] = 0
                    feat['rot_xz_corr'] = 0
                    feat['rot_yz_corr'] = 0
            else:
                feat['acc_xy_corr'] = 0
                feat['acc_xz_corr'] = 0
                feat['acc_yz_corr'] = 0
                feat['rot_wx_corr'] = 0
                feat['rot_wy_corr'] = 0
                feat['rot_wz_corr'] = 0
                feat['rot_xy_corr'] = 0
                feat['rot_xz_corr'] = 0
                feat['rot_yz_corr'] = 0
            
            features.append(feat)
        
        return pd.DataFrame(features)
    
    def train_imu_models(self, X_train, y_train, X_val, y_val):
        """Train models specifically optimized for IMU data."""
        print("🤖 Training IMU-optimized models...")
        
        models = {}
        scores = {}
        
        # Random Forest (good for IMU data)
        print("  Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        models['rf'] = rf
        scores['rf'] = rf.score(X_val, y_val)
        
        # XGBoost (excellent for sensor data)
        print("  Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)
        models['xgb'] = xgb_model
        scores['xgb'] = xgb_model.score(X_val, y_val)
        
        # LightGBM (fast and good for IMU)
        print("  Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        lgb_model.fit(X_train, y_train)
        models['lgb'] = lgb_model
        scores['lgb'] = lgb_model.score(X_val, y_val)
        
        # Print results
        print("\n📊 IMU Model Performance:")
        for model_name, score in scores.items():
            print(f"  {model_name.upper()}: {score:.4f}")
        
        return models, scores
    
    def run_imu_pipeline(self, train_file, test_file):
        """Run the complete IMU-focused pipeline."""
        print("🎯 Starting IMU-Focused Pipeline")
        print("="*50)
        
        # Load IMU data only
        print("📚 Loading training IMU data...")
        train_imu = self.load_imu_data_only(train_file)
        
        # Sample if too large
        if len(train_imu) > self.sample_size:
            train_imu = train_imu.sample(n=self.sample_size, random_state=42)
            print(f"Sampled to {len(train_imu)} rows")
        
        # Extract IMU features
        train_features = self.extract_imu_features(train_imu)
        print(f"✅ Training features: {train_features.shape}")
        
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
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train IMU-optimized models
        models, scores = self.train_imu_models(X_train, y_train, X_val, y_val)
        
        # Load and process test data
        print("\n🔮 Processing test IMU data...")
        test_imu = self.load_imu_data_only(test_file)
        test_features = self.extract_imu_features(test_imu)
        
        # Prepare test features
        test_feature_cols = [col for col in test_features.columns 
                           if col not in ['sequence_id']]
        X_test = test_features[test_feature_cols].fillna(0)
        
        # Ensure same columns as training
        missing_cols = set(feature_cols) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test[feature_cols]
        
        # Scale test features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Make predictions with best model
        best_model_name = max(scores, key=scores.get)
        best_model = models[best_model_name]
        
        print(f"\n🏆 Using best IMU model: {best_model_name.upper()}")
        predictions = best_model.predict(X_test_scaled)
        predicted_gestures = gesture_encoder.inverse_transform(predictions)
        
        # Create submission
        submission = pd.DataFrame({
            'sequence_id': test_features['sequence_id'],
            'gesture': predicted_gestures
        })
        
        submission.to_csv('imu_submission.csv', index=False)
        print("✅ Submission saved as 'imu_submission.csv'")
        
        # Print summary
        print("\n" + "="*50)
        print("🎉 IMU PIPELINE COMPLETED!")
        print("="*50)
        print(f"🏆 Best Model: {best_model_name.upper()}")
        print(f"🎯 Best Score: {scores[best_model_name]:.4f}")
        print(f"📊 Features used: {len(feature_cols)} IMU features")
        print(f"📁 Submission: imu_submission.csv")
        print("="*50)
        
        return submission, models, scores

# Run the pipeline
if __name__ == "__main__":
    pipeline = IMUFocusedPipeline(sample_size=5000)
    submission, models, scores = pipeline.run_imu_pipeline(
        "data/train.csv", 
        "data/test.csv"
    )
