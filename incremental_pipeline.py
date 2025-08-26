#!/usr/bin/env python3
"""
CMI - Incremental Learning Pipeline
Handles large-scale processing with incremental model updates
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')
import gc

class IncrementalCMIPipeline:
    """Incremental learning pipeline for large-scale CMI data."""
    
    def __init__(self, batch_size=1000, model_type='rf'):
        self.batch_size = batch_size
        self.model_type = model_type
        self.models = {}
        self.encoders = {}
        self.feature_columns = None
        self.is_initialized = False
        
    def initialize_models(self, n_classes):
        """Initialize models for incremental learning."""
        print(f"🎯 Initializing {self.model_type} models for {n_classes} classes...")
        
        if self.model_type == 'rf':
            self.models['rf'] = RandomForestClassifier(
                n_estimators=50,
                warm_start=True,  # Enable incremental learning
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'sgd':
            self.models['sgd'] = SGDClassifier(
                loss='log_loss',
                random_state=42,
                max_iter=1000
            )
        elif self.model_type == 'xgb':
            self.models['xgb'] = xgb.XGBClassifier(
                n_estimators=50,
                learning_rate=0.1,
                random_state=42,
                enable_categorical=False
            )
        elif self.model_type == 'lgb':
            self.models['lgb'] = lgb.LGBMClassifier(
                n_estimators=50,
                learning_rate=0.1,
                random_state=42
            )
        
        self.is_initialized = True
    
    def extract_features_incremental(self, batch_data):
        """Extract features from a batch of data."""
        features = []
        
        for seq_id in batch_data['sequence_id'].unique():
            seq_data = batch_data[batch_data['sequence_id'] == seq_id]
            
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
                        feat[f'{col}_range'] = values.max() - values.min()
                    else:
                        feat[f'{col}_mean'] = 0
                        feat[f'{col}_std'] = 0
                        feat[f'{col}_min'] = 0
                        feat[f'{col}_max'] = 0
                        feat[f'{col}_range'] = 0
            
            features.append(feat)
        
        return pd.DataFrame(features)
    
    def update_model_incremental(self, X_batch, y_batch, model_name):
        """Update model incrementally with new batch."""
        model = self.models[model_name]
        
        if not self.is_initialized:
            # First training
            if model_name == 'rf':
                model.fit(X_batch, y_batch)
                model.n_estimators += 10  # Add more trees for next batch
            elif model_name == 'sgd':
                model.partial_fit(X_batch, y_batch, classes=np.unique(y_batch))
            elif model_name == 'xgb':
                model.fit(X_batch, y_batch)
            elif model_name == 'lgb':
                model.fit(X_batch, y_batch)
            
            print(f"🎯 Model {model_name} initialized with {len(X_batch)} samples")
        else:
            # Incremental update
            if model_name == 'rf':
                model.n_estimators += 10
                model.fit(X_batch, y_batch)
            elif model_name == 'sgd':
                model.partial_fit(X_batch, y_batch)
            elif model_name == 'xgb':
                model.fit(X_batch, y_batch, xgb_model=model)
            elif model_name == 'lgb':
                model.fit(X_batch, y_batch, init_model=model)
            
            print(f"🔄 Model {model_name} updated with {len(X_batch)} new samples")
    
    def process_batches_incremental(self, data_file, is_training=True):
        """Process data in batches with incremental learning."""
        print(f"🌊 Processing {'training' if is_training else 'test'} data in batches...")
        
        batch_count = 0
        all_features = []
        
        # Process data in batches
        for batch in pd.read_csv(data_file, chunksize=self.batch_size):
            batch_count += 1
            print(f"📦 Processing batch {batch_count} ({len(batch)} rows)")
            
            # Extract features from batch
            batch_features = self.extract_features_incremental(batch)
            
            if len(batch_features) == 0:
                continue
            
            # For training data, update models incrementally
            if is_training and 'gesture' in batch_features.columns:
                # Prepare training features
                train_batch = batch_features.dropna(subset=['gesture'])
                
                if len(train_batch) > 10:
                    # Initialize models if needed
                    if not self.is_initialized:
                        unique_gestures = train_batch['gesture'].unique()
                        self.initialize_models(len(unique_gestures))
                        
                        # Initialize encoders
                        self.encoders['gesture'] = LabelEncoder()
                        self.encoders['gesture'].fit(unique_gestures)
                    
                    # Prepare feature matrix
                    feature_cols = [col for col in train_batch.columns 
                                  if col not in ['sequence_id', 'gesture']]
                    
                    if self.feature_columns is None:
                        self.feature_columns = feature_cols
                    
                    X_batch = train_batch[self.feature_columns].fillna(0)
                    y_batch = self.encoders['gesture'].transform(train_batch['gesture'])
                    
                    # Update all models
                    for model_name in self.models.keys():
                        self.update_model_incremental(X_batch, y_batch, model_name)
            
            # Store features for later processing
            all_features.append(batch_features)
            
            # Memory management
            if batch_count % 10 == 0:
                gc.collect()
                print(f"🧹 Memory cleanup after {batch_count} batches")
        
        # Combine all features
        combined_features = pd.concat(all_features, ignore_index=True)
        print(f"✅ Processed {batch_count} batches, total features: {combined_features.shape}")
        
        return combined_features
    
    def predict_incremental(self, X_test, model_name='rf'):
        """Make predictions using incremental model."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        predictions = model.predict(X_test)
        
        if 'gesture' in self.encoders:
            predicted_gestures = self.encoders['gesture'].inverse_transform(predictions)
        else:
            predicted_gestures = predictions
        
        return predicted_gestures
    
    def run_incremental_pipeline(self, train_file, test_file):
        """Run the complete incremental learning pipeline."""
        print("🚀 Starting Incremental Learning Pipeline")
        print("="*50)
        
        # Process training data incrementally
        print("📚 Processing training data incrementally...")
        train_features = self.process_batches_incremental(train_file, is_training=True)
        
        # Process test data
        print("\n🔮 Processing test data...")
        test_features = self.process_batches_incremental(test_file, is_training=False)
        
        # Prepare test features for prediction
        if self.feature_columns is not None:
            test_feature_cols = [col for col in test_features.columns 
                               if col not in ['sequence_id']]
            X_test = test_features[test_feature_cols].fillna(0)
            
            # Ensure same columns as training
            missing_cols = set(self.feature_columns) - set(X_test.columns)
            for col in missing_cols:
                X_test[col] = 0
            X_test = X_test[self.feature_columns]
            
            # Make predictions with all models
            predictions = {}
            for model_name in self.models.keys():
                print(f"🔮 Making predictions with {model_name}...")
                pred_gestures = self.predict_incremental(X_test, model_name)
                predictions[model_name] = pred_gestures
            
            # Create ensemble prediction (simple voting)
            print("🏆 Creating ensemble predictions...")
            ensemble_predictions = []
            for i in range(len(X_test)):
                votes = [predictions[model_name][i] for model_name in self.models.keys()]
                ensemble_predictions.append(max(set(votes), key=votes.count))
            
            # Create submission
            submission = pd.DataFrame({
                'sequence_id': test_features['sequence_id'],
                'gesture': ensemble_predictions
            })
            
            submission.to_csv('incremental_submission.csv', index=False)
            print("✅ Submission saved as 'incremental_submission.csv'")
            
            # Print summary
            print("\n" + "="*50)
            print("🎉 INCREMENTAL PIPELINE COMPLETED!")
            print("="*50)
            print(f"🤖 Models trained: {list(self.models.keys())}")
            print(f"📊 Predictions made: {len(ensemble_predictions)}")
            print(f"📁 Submission: incremental_submission.csv")
            print("="*50)
            
            return submission, self.models
        
        else:
            print("❌ No models were trained!")
            return None, None

# Run the pipeline
if __name__ == "__main__":
    # Initialize incremental pipeline
    incremental_pipeline = IncrementalCMIPipeline(batch_size=500, model_type='rf')
    
    # Run the pipeline
    submission, models = incremental_pipeline.run_incremental_pipeline(
        "data/train.csv", 
        "data/test.csv"
    )
    
    print("✅ Incremental pipeline completed!")
