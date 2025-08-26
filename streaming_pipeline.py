#!/usr/bin/env python3
"""
CMI - Streaming Pipeline for Real-time Processing
Processes data in real-time chunks with incremental learning
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')
from collections import deque
import time

class StreamingCMIPipeline:
    """Real-time streaming pipeline for CMI competition."""
    
    def __init__(self, buffer_size=1000, chunk_size=100):
        self.buffer_size = buffer_size
        self.chunk_size = chunk_size
        self.data_buffer = deque(maxlen=buffer_size)
        self.model = RandomForestClassifier(
            n_estimators=50, 
            warm_start=True,  # Enable incremental learning
            random_state=42
        )
        self.gesture_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_columns = None
        
    def extract_features_streaming(self, chunk_data):
        """Extract features from a data chunk."""
        features = []
        
        for seq_id in chunk_data['sequence_id'].unique():
            seq_data = chunk_data[chunk_data['sequence_id'] == seq_id]
            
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
            
            # IMU features (accelerometer and rotation)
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
    
    def update_model(self, X_chunk, y_chunk):
        """Update model with new chunk of data."""
        if not self.is_trained:
            # First training
            self.model.fit(X_chunk, y_chunk)
            self.is_trained = True
            print(f"🎯 Model trained with {len(X_chunk)} samples")
        else:
            # Incremental update
            self.model.n_estimators += 10  # Add more trees
            self.model.fit(X_chunk, y_chunk)
            print(f"🔄 Model updated with {len(X_chunk)} new samples")
    
    def process_stream(self, data_file, output_file="streaming_predictions.csv"):
        """Process data stream in real-time."""
        print("🌊 Starting Streaming Pipeline")
        print("="*50)
        
        predictions_buffer = []
        sequence_buffer = []
        
        # Process data in chunks
        chunk_count = 0
        
        for chunk in pd.read_csv(data_file, chunksize=self.chunk_size):
            chunk_count += 1
            start_time = time.time()
            
            print(f"\n📦 Processing chunk {chunk_count} ({len(chunk)} rows)")
            
            # Extract features from chunk
            chunk_features = self.extract_features_streaming(chunk)
            
            if len(chunk_features) == 0:
                continue
            
            # Add to buffer
            self.data_buffer.extend(chunk_features.to_dict('records'))
            
            # Process buffer when it's full or we have training data
            if len(self.data_buffer) >= self.buffer_size or chunk_count % 10 == 0:
                buffer_df = pd.DataFrame(list(self.data_buffer))
                
                # Separate training and prediction data
                train_data = buffer_df.dropna(subset=['gesture'])
                pred_data = buffer_df[buffer_df['gesture'].isna()]
                
                # Train/update model if we have training data
                if len(train_data) > 10:
                    # Prepare training features
                    feature_cols = [col for col in train_data.columns 
                                  if col not in ['sequence_id', 'gesture']]
                    
                    if self.feature_columns is None:
                        self.feature_columns = feature_cols
                    
                    X_train = train_data[self.feature_columns].fillna(0)
                    
                    # Encode gestures
                    if not self.is_trained:
                        y_train = self.gesture_encoder.fit_transform(train_data['gesture'])
                    else:
                        # Handle new gestures
                        known_gestures = set(self.gesture_encoder.classes_)
                        new_gestures = set(train_data['gesture'].unique()) - known_gestures
                        
                        if new_gestures:
                            print(f"⚠️  New gestures detected: {new_gestures}")
                            # Re-encode with new gestures
                            all_gestures = list(known_gestures) + list(new_gestures)
                            self.gesture_encoder = LabelEncoder()
                            self.gesture_encoder.fit(all_gestures)
                        
                        y_train = self.gesture_encoder.transform(train_data['gesture'])
                    
                    # Update model
                    self.update_model(X_train, y_train)
                
                # Make predictions if we have prediction data
                if len(pred_data) > 0 and self.is_trained:
                    X_pred = pred_data[self.feature_columns].fillna(0)
                    chunk_predictions = self.model.predict(X_pred)
                    predicted_gestures = self.gesture_encoder.inverse_transform(chunk_predictions)
                    
                    # Store predictions
                    for seq_id, pred_gesture in zip(pred_data['sequence_id'], predicted_gestures):
                        predictions_buffer.append({
                            'sequence_id': seq_id,
                            'gesture': pred_gesture
                        })
                        sequence_buffer.append(seq_id)
                
                # Clear buffer
                self.data_buffer.clear()
            
            # Timing
            elapsed = time.time() - start_time
            print(f"⏱️  Chunk processed in {elapsed:.2f}s")
            
            # Memory management
            if chunk_count % 50 == 0:
                print(f"🧹 Memory cleanup - Processed {chunk_count} chunks")
        
        # Save predictions
        if predictions_buffer:
            predictions_df = pd.DataFrame(predictions_buffer)
            predictions_df.to_csv(output_file, index=False)
            print(f"\n✅ Predictions saved to {output_file}")
            print(f"📊 Total predictions: {len(predictions_buffer)}")
        
        print("\n" + "="*50)
        print("🎉 STREAMING PIPELINE COMPLETED!")
        print("="*50)
        
        return predictions_df if predictions_buffer else None
    
    def process_training_stream(self, train_file, test_file):
        """Process training data in stream, then predict on test data."""
        print("🎓 Training Stream Processing")
        print("="*50)
        
        # First, process training data in stream
        print("📚 Processing training data stream...")
        self.process_stream(train_file, "temp_training.csv")
        
        # Now process test data
        print("\n🔮 Processing test data stream...")
        test_predictions = self.process_stream(test_file, "streaming_submission.csv")
        
        return test_predictions

# Example usage
if __name__ == "__main__":
    # Initialize streaming pipeline
    stream_pipeline = StreamingCMIPipeline(buffer_size=500, chunk_size=50)
    
    # Process training and test data
    predictions = stream_pipeline.process_training_stream(
        "data/train.csv", 
        "data/test.csv"
    )
    
    print("✅ Streaming pipeline completed!")
