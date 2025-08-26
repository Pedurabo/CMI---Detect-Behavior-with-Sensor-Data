#!/usr/bin/env python3
"""
CMI - Sample-Based Pipeline with Stratified Sampling
Uses stratified sampling to create manageable datasets while preserving class distribution
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class SampledCMIPipeline:
    """Sample-based pipeline using stratified sampling."""
    
    def __init__(self, sample_size=10000, test_size=0.2):
        self.sample_size = sample_size
        self.test_size = test_size
        self.models = {}
        self.encoders = {}
        
    def create_stratified_sample(self, data, target_col='gesture', sample_size=None):
        """Create stratified sample preserving class distribution."""
        if sample_size is None:
            sample_size = self.sample_size
            
        print(f"📊 Creating stratified sample of {sample_size} rows...")
        
        # Get gesture distribution
        gesture_counts = data[target_col].value_counts()
        print(f"Original gesture distribution:")
        for gesture, count in gesture_counts.items():
            print(f"  {gesture}: {count}")
        
        # Calculate sampling ratios
        total_samples = len(data)
        sampling_ratio = min(sample_size / total_samples, 1.0)
        
        # Create stratified sample
        sampled_data = data.groupby(target_col, group_keys=False).apply(
            lambda x: x.sample(frac=sampling_ratio, random_state=42)
        )
        
        # If we need more samples, add randomly
        if len(sampled_data) < sample_size:
            remaining = sample_size - len(sampled_data)
            remaining_data = data[~data.index.isin(sampled_data.index)]
            additional = remaining_data.sample(n=min(remaining, len(remaining_data)), random_state=42)
            sampled_data = pd.concat([sampled_data, additional])
        
        print(f"✅ Sampled data shape: {sampled_data.shape}")
        print(f"Sampled gesture distribution:")
        sampled_counts = sampled_data[target_col].value_counts()
        for gesture, count in sampled_counts.items():
            print(f"  {gesture}: {count}")
        
        return sampled_data
    
    def extract_features_sampled(self, data):
        """Extract features from sampled data."""
        print("🔧 Extracting features from sampled data...")
        
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        available_imu = [col for col in imu_cols if col in data.columns]
        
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
                    feat[f'{col}_q25'] = values.quantile(0.25)
                    feat[f'{col}_q75'] = values.quantile(0.75)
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
            
            # Cross-sensor features
            if all(col in available_imu for col in ['acc_x', 'acc_y', 'acc_z']):
                acc_magnitude = np.sqrt(
                    seq_data['acc_x']**2 + seq_data['acc_y']**2 + seq_data['acc_z']**2
                ).dropna()
                if len(acc_magnitude) > 0:
                    feat['acc_magnitude_mean'] = acc_magnitude.mean()
                    feat['acc_magnitude_std'] = acc_magnitude.std()
                    feat['acc_magnitude_max'] = acc_magnitude.max()
                else:
                    feat['acc_magnitude_mean'] = 0
                    feat['acc_magnitude_std'] = 0
                    feat['acc_magnitude_max'] = 0
            
            features.append(feat)
        
        return pd.DataFrame(features)
    
    def train_models_sampled(self, X_train, y_train, X_val, y_val):
        """Train multiple models on sampled data."""
        print("🤖 Training models on sampled data...")
        
        models = {}
        scores = {}
        
        # Random Forest
        print("  Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        models['rf'] = rf
        scores['rf'] = rf.score(X_val, y_val)
        
        # XGBoost
        print("  Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)
        models['xgb'] = xgb_model
        scores['xgb'] = xgb_model.score(X_val, y_val)
        
        # LightGBM
        print("  Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        lgb_model.fit(X_train, y_train)
        models['lgb'] = lgb_model
        scores['lgb'] = lgb_model.score(X_val, y_val)
        
        # Print results
        print("\n📊 Model Performance:")
        for model_name, score in scores.items():
            print(f"  {model_name.upper()}: {score:.4f}")
        
        return models, scores
    
    def cross_validate_sampled(self, X, y, cv_folds=5):
        """Cross-validate models on sampled data."""
        print(f"🔄 Cross-validating with {cv_folds} folds...")
        
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        models = {
            'rf': RandomForestClassifier(n_estimators=100, random_state=42),
            'xgb': xgb.XGBClassifier(n_estimators=100, random_state=42),
            'lgb': lgb.LGBMClassifier(n_estimators=100, random_state=42)
        }
        
        cv_scores = {name: [] for name in models.keys()}
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            print(f"  Fold {fold}/{cv_folds}")
            
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            for name, model in models.items():
                model.fit(X_train_fold, y_train_fold)
                score = model.score(X_val_fold, y_val_fold)
                cv_scores[name].append(score)
                print(f"    {name.upper()}: {score:.4f}")
        
        # Print average scores
        print("\n📊 Cross-Validation Results:")
        for name, scores in cv_scores.items():
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            print(f"  {name.upper()}: {mean_score:.4f} ± {std_score:.4f}")
        
        return cv_scores
    
    def run_sampled_pipeline(self, train_file, test_file, sample_size=None):
        """Run the complete sampled pipeline."""
        print("🎯 Starting Sampled CMI Pipeline")
        print("="*50)
        
        # Load training data
        print("📚 Loading training data...")
        train_data = pd.read_csv(train_file)
        print(f"Original training data: {train_data.shape}")
        
        # Create stratified sample
        sampled_train = self.create_stratified_sample(
            train_data, target_col='gesture', sample_size=sample_size
        )
        
        # Extract features from sampled data
        train_features = self.extract_features_sampled(sampled_train)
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
        
        # Cross-validation
        cv_scores = self.cross_validate_sampled(X, y)
        
        # Split for final training
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=42, stratify=y
        )
        
        # Train final models
        models, scores = self.train_models_sampled(X_train, y_train, X_val, y_val)
        
        # Load and process test data
        print("\n🔮 Processing test data...")
        test_data = pd.read_csv(test_file)
        print(f"Test data: {test_data.shape}")
        
        # Sample test data if too large
        if len(test_data) > 5000:
            test_data = test_data.sample(n=5000, random_state=42)
            print(f"Sampled test data: {test_data.shape}")
        
        # Extract test features
        test_features = self.extract_features_sampled(test_data)
        
        # Prepare test features
        test_feature_cols = [col for col in test_features.columns 
                           if col not in ['sequence_id']]
        X_test = test_features[test_feature_cols].fillna(0)
        
        # Ensure same columns
        missing_cols = set(X.columns) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test[X.columns]
        
        # Make predictions with best model
        best_model_name = max(scores, key=scores.get)
        best_model = models[best_model_name]
        
        print(f"\n🏆 Using best model: {best_model_name.upper()}")
        predictions = best_model.predict(X_test)
        predicted_gestures = gesture_encoder.inverse_transform(predictions)
        
        # Create submission
        submission = pd.DataFrame({
            'sequence_id': test_features['sequence_id'],
            'gesture': predicted_gestures
        })
        
        submission.to_csv('sampled_submission.csv', index=False)
        print("✅ Submission saved as 'sampled_submission.csv'")
        
        # Print summary
        print("\n" + "="*50)
        print("🎉 SAMPLED PIPELINE COMPLETED!")
        print("="*50)
        print(f"🏆 Best Model: {best_model_name.upper()}")
        print(f"🎯 Best Score: {scores[best_model_name]:.4f}")
        print(f"📊 Cross-validation: {np.mean(cv_scores[best_model_name]):.4f} ± {np.std(cv_scores[best_model_name]):.4f}")
        print(f"📁 Submission: sampled_submission.csv")
        print("="*50)
        
        return submission, models, scores, cv_scores

# Run the pipeline
if __name__ == "__main__":
    pipeline = SampledCMIPipeline(sample_size=5000, test_size=0.2)
    submission, models, scores, cv_scores = pipeline.run_sampled_pipeline(
        "data/train.csv", 
        "data/test.csv"
    )
