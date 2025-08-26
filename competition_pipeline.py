#!/usr/bin/env python3
"""
CMI - Competition Pipeline
Robust pipeline for the Kaggle competition
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class CompetitionPipeline:
    def __init__(self):
        self.gesture_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.models = {}
        
    def load_data_safe(self, file_path, sample_size=None):
        """Load data safely, handling different column structures."""
        print(f"📚 Loading {file_path}...")
        
        # First, check what columns exist
        sample_df = pd.read_csv(file_path, nrows=5)
        print(f"Available columns: {list(sample_df.columns)}")
        
        # Load data with or without sampling
        if sample_size:
            data = pd.read_csv(file_path, nrows=sample_size)
        else:
            data = pd.read_csv(file_path)
            
        print(f"✅ Loaded {data.shape[0]} rows, {data.shape[1]} columns")
        return data
    
    def extract_imu_features(self, data):
        """Extract comprehensive IMU features."""
        print("🔧 Extracting IMU features...")
        
        # IMU columns
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        
        # Group by sequence and extract features
        features = []
        sequences = data['sequence_id'].unique()
        print(f"Processing {len(sequences)} sequences...")
        
        for i, seq_id in enumerate(sequences):
            if i % 100 == 0:
                print(f"  Processed {i}/{len(sequences)} sequences")
                
            seq_data = data[data['sequence_id'] == seq_id]
            
            if len(seq_data) == 0:
                continue
                
            # Basic sequence info
            feat = {
                'sequence_id': seq_id,
                'sequence_length': len(seq_data),
                'subject': seq_data['subject'].iloc[0] if 'subject' in seq_data.columns else 0
            }
            
            # Add gesture if available (training data)
            if 'gesture' in seq_data.columns:
                feat['gesture'] = seq_data['gesture'].iloc[0]
            
            # IMU features for each sensor
            for col in imu_cols:
                if col in seq_data.columns:
                    values = seq_data[col].dropna()
                    
                    if len(values) > 0:
                        # Statistical features
                        feat[f'{col}_mean'] = values.mean()
                        feat[f'{col}_std'] = values.std()
                        feat[f'{col}_min'] = values.min()
                        feat[f'{col}_max'] = values.max()
                        feat[f'{col}_range'] = values.max() - values.min()
                        feat[f'{col}_median'] = values.median()
                        feat[f'{col}_skew'] = values.skew() if len(values) > 2 else 0
                        feat[f'{col}_kurt'] = values.kurtosis() if len(values) > 2 else 0
                        feat[f'{col}_q25'] = values.quantile(0.25)
                        feat[f'{col}_q75'] = values.quantile(0.75)
                        feat[f'{col}_iqr'] = values.quantile(0.75) - values.quantile(0.25)
                        
                        # Additional features
                        feat[f'{col}_abs_mean'] = np.abs(values).mean()
                        feat[f'{col}_abs_std'] = np.abs(values).std()
                        feat[f'{col}_zero_crossings'] = np.sum(np.diff(np.signbit(values).astype(int)))
                    else:
                        # Fill with zeros if no data
                        for suffix in ['mean', 'std', 'min', 'max', 'range', 'median', 'skew', 'kurt', 'q25', 'q75', 'iqr', 'abs_mean', 'abs_std', 'zero_crossings']:
                            feat[f'{col}_{suffix}'] = 0
            
            # Derived features
            if all(col in seq_data.columns for col in ['acc_x', 'acc_y', 'acc_z']):
                acc_x = seq_data['acc_x'].dropna()
                acc_y = seq_data['acc_y'].dropna()
                acc_z = seq_data['acc_z'].dropna()
                
                if len(acc_x) > 0 and len(acc_y) > 0 and len(acc_z) > 0:
                    # Acceleration magnitude
                    acc_magnitude = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
                    feat['acc_magnitude_mean'] = acc_magnitude.mean()
                    feat['acc_magnitude_std'] = acc_magnitude.std()
                    feat['acc_magnitude_max'] = acc_magnitude.max()
                    feat['acc_magnitude_min'] = acc_magnitude.min()
                else:
                    feat['acc_magnitude_mean'] = 0
                    feat['acc_magnitude_std'] = 0
                    feat['acc_magnitude_max'] = 0
                    feat['acc_magnitude_min'] = 0
            
            features.append(feat)
        
        feature_df = pd.DataFrame(features)
        print(f"✅ Extracted {feature_df.shape[1]} features for {feature_df.shape[0]} sequences")
        return feature_df
    
    def prepare_training_data(self, feature_df):
        """Prepare training data with proper encoding and scaling."""
        print("📊 Preparing training data...")
        
        # Filter sequences with gestures
        train_features = feature_df.dropna(subset=['gesture'])
        
        if len(train_features) == 0:
            raise ValueError("No training data with gestures found!")
        
        # Encode gestures
        y = self.gesture_encoder.fit_transform(train_features['gesture'])
        
        # Prepare feature matrix (exclude non-feature columns)
        exclude_cols = ['sequence_id', 'gesture', 'subject']
        feature_cols = [col for col in train_features.columns if col not in exclude_cols]
        X = train_features[feature_cols].fillna(0)
        
        print(f"📊 Training matrix: {X.shape}, Classes: {len(np.unique(y))}")
        print(f"Feature columns: {len(feature_cols)}")
        
        return X, y, feature_cols
    
    def train_models(self, X, y, feature_cols):
        """Train multiple models."""
        print("🤖 Training models...")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train Random Forest
        print("  Training Random Forest...")
        rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_scaled, y_train)
        rf_score = rf_model.score(X_val_scaled, y_val)
        
        # Train XGBoost
        print("  Training XGBoost...")
        xgb_model = xgb.XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')
        xgb_model.fit(X_train_scaled, y_train)
        xgb_score = xgb_model.score(X_val_scaled, y_val)
        
        # Train LightGBM
        print("  Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(n_estimators=200, random_state=42, verbose=-1)
        lgb_model.fit(X_train_scaled, y_train)
        lgb_score = lgb_model.score(X_val_scaled, y_val)
        
        # Store models
        self.models = {
            'rf': rf_model,
            'xgb': xgb_model,
            'lgb': lgb_model
        }
        
        scores = {
            'rf': rf_score,
            'xgb': xgb_score,
            'lgb': lgb_score
        }
        
        print(f"📊 Model Performance:")
        for model_name, score in scores.items():
            print(f"  {model_name.upper()}: {score:.4f}")
        
        return scores, feature_cols
    
    def predict_test_data(self, test_features, feature_cols):
        """Make predictions on test data."""
        print("🔮 Making predictions...")
        
        # Prepare test features
        test_feature_cols = [col for col in test_features.columns if col not in ['sequence_id', 'subject']]
        X_test = test_features[test_feature_cols].fillna(0)
        
        # Ensure same columns as training
        missing_cols = set(feature_cols) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test[feature_cols]
        
        # Scale features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Make ensemble predictions
        predictions = {}
        for model_name, model in self.models.items():
            pred = model.predict(X_test_scaled)
            predictions[model_name] = pred
        
        # Ensemble prediction (majority vote)
        ensemble_pred = []
        for i in range(len(X_test)):
            votes = [predictions[model][i] for model in self.models.keys()]
            ensemble_pred.append(max(set(votes), key=votes.count))
        
        # Convert back to gesture names
        predicted_gestures = self.gesture_encoder.inverse_transform(ensemble_pred)
        
        return predicted_gestures
    
    def run_competition_pipeline(self, train_file, test_file, train_sample_size=50000):
        """Run the complete competition pipeline."""
        print("🚀 CMI Competition Pipeline")
        print("="*50)
        
        try:
            # Load training data
            train_data = self.load_data_safe(train_file, sample_size=train_sample_size)
            
            # Extract features from training data
            train_features = self.extract_imu_features(train_data)
            
            # Prepare training data
            X, y, feature_cols = self.prepare_training_data(train_features)
            
            # Train models
            scores, feature_cols = self.train_models(X, y, feature_cols)
            
            # Load and process test data
            print("\n🔮 Processing test data...")
            test_data = self.load_data_safe(test_file)
            test_features = self.extract_imu_features(test_data)
            
            # Make predictions
            predicted_gestures = self.predict_test_data(test_features, feature_cols)
            
            # Create submission
            submission = pd.DataFrame({
                'sequence_id': test_features['sequence_id'],
                'gesture': predicted_gestures
            })
            
            # Save submission
            submission_file = 'competition_submission.csv'
            submission.to_csv(submission_file, index=False)
            
            print(f"\n✅ Submission saved as '{submission_file}'")
            print(f"📊 Made {len(predicted_gestures)} predictions")
            print(f"🎯 Sample predictions: {predicted_gestures[:5]}")
            
            # Print gesture distribution
            gesture_counts = pd.Series(predicted_gestures).value_counts()
            print(f"\n📈 Predicted gesture distribution:")
            for gesture, count in gesture_counts.head(10).items():
                print(f"  {gesture}: {count}")
            
            return submission, self.models, scores
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            raise

if __name__ == "__main__":
    pipeline = CompetitionPipeline()
    submission, models, scores = pipeline.run_competition_pipeline(
        "data/train.csv",
        "data/test.csv",
        train_sample_size=50000  # Adjust based on your system's memory
    )
