"""
Evaluation API utilities for CMI - Detect Behavior with Sensor Data competition.
Handles the competition's Python evaluation API that serves test data one sequence at a time.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import joblib

logger = logging.getLogger(__name__)

class CMIEvaluationAPI:
    """
    Utility class for handling the competition's evaluation API.
    
    The competition uses a Python evaluation API that serves test data one sequence at a time.
    This class helps manage the prediction process for this API format.
    """
    
    def __init__(self, model_path: str, feature_engineer, label_encoder):
        """
        Initialize the evaluation API handler.
        
        Args:
            model_path: Path to the trained model
            feature_engineer: Feature engineering object
            label_encoder: Label encoder for gesture predictions
        """
        self.model_path = Path(model_path)
        self.feature_engineer = feature_engineer
        self.label_encoder = label_encoder
        self.model = None
        self.sensor_cols = None
        
        # Load the trained model
        self._load_model()
    
    def _load_model(self):
        """Load the trained model from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        logger.info(f"Loading model from {self.model_path}")
        self.model = joblib.load(self.model_path)
        logger.info("Model loaded successfully")
    
    def set_sensor_columns(self, sensor_cols: Dict[str, List[str]]):
        """
        Set sensor column mapping.
        
        Args:
            sensor_cols: Dictionary mapping sensor types to column names
        """
        self.sensor_cols = sensor_cols
        logger.info("Sensor columns set for evaluation")
    
    def predict_sequence(self, sequence_data: pd.DataFrame) -> str:
        """
        Predict gesture for a single sequence.
        
        Args:
            sequence_data: DataFrame containing sensor data for one sequence
            
        Returns:
            Predicted gesture name
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        if self.sensor_cols is None:
            raise ValueError("Sensor columns not set")
        
        # Extract features for the sequence
        features = self.feature_engineer.extract_all_features(sequence_data, self.sensor_cols)
        
        # Make prediction
        prediction_encoded = self.model.predict(features)
        
        # Convert back to original gesture name
        prediction = self.label_encoder.inverse_transform(prediction_encoded)[0]
        
        return prediction
    
    def predict_batch(self, sequences_data: List[pd.DataFrame]) -> List[str]:
        """
        Predict gestures for multiple sequences.
        
        Args:
            sequences_data: List of DataFrames, each containing sensor data for one sequence
            
        Returns:
            List of predicted gesture names
        """
        predictions = []
        
        for i, sequence_data in enumerate(sequences_data):
            try:
                prediction = self.predict_sequence(sequence_data)
                predictions.append(prediction)
                
                if (i + 1) % 100 == 0:
                    logger.info(f"Processed {i + 1} sequences")
                    
            except Exception as e:
                logger.error(f"Error predicting sequence {i}: {str(e)}")
                # Return a default prediction or raise the error
                predictions.append("unknown_gesture")
        
        return predictions
    
    def validate_sequence_data(self, sequence_data: pd.DataFrame) -> bool:
        """
        Validate that sequence data has the expected structure.
        
        Args:
            sequence_data: DataFrame containing sensor data for one sequence
            
        Returns:
            True if data is valid
        """
        required_columns = ['sequence_id', 'sequence_counter']
        
        # Check required columns
        for col in required_columns:
            if col not in sequence_data.columns:
                logger.error(f"Missing required column: {col}")
                return False
        
        # Check for sensor data
        if self.sensor_cols:
            total_sensor_cols = sum(len(cols) for sensor_type, cols in self.sensor_cols.items() 
                                  if sensor_type != 'metadata')
            if total_sensor_cols == 0:
                logger.error("No sensor columns found")
                return False
        
        return True
    
    def get_sequence_info(self, sequence_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Get information about a sequence.
        
        Args:
            sequence_data: DataFrame containing sensor data for one sequence
            
        Returns:
            Dictionary with sequence information
        """
        info = {
            'sequence_id': sequence_data['sequence_id'].iloc[0] if 'sequence_id' in sequence_data.columns else None,
            'sequence_length': len(sequence_data),
            'subject': sequence_data['subject'].iloc[0] if 'subject' in sequence_data.columns else None,
            'has_imu_data': any('acc_' in col or 'rot_' in col for col in sequence_data.columns),
            'has_thermopile_data': any('thm_' in col for col in sequence_data.columns),
            'has_tof_data': any('tof_' in col for col in sequence_data.columns),
            'missing_sensor_data': sequence_data.isnull().sum().sum()
        }
        
        return info

def create_evaluation_submission(model_path: str, test_data: pd.DataFrame, 
                               feature_engineer, label_encoder, 
                               sensor_cols: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Create submission file for evaluation.
    
    Args:
        model_path: Path to the trained model
        test_data: Test data DataFrame
        feature_engineer: Feature engineering object
        label_encoder: Label encoder for gesture predictions
        sensor_cols: Dictionary mapping sensor types to column names
        
    Returns:
        DataFrame with predictions in submission format
    """
    # Initialize evaluation API
    eval_api = CMIEvaluationAPI(model_path, feature_engineer, label_encoder)
    eval_api.set_sensor_columns(sensor_cols)
    
    # Group test data by sequence
    sequences = []
    sequence_ids = []
    
    for seq_id in test_data['sequence_id'].unique():
        seq_data = test_data[test_data['sequence_id'] == seq_id].copy()
        sequences.append(seq_data)
        sequence_ids.append(seq_id)
    
    logger.info(f"Processing {len(sequences)} sequences")
    
    # Make predictions
    predictions = eval_api.predict_batch(sequences)
    
    # Create submission DataFrame
    submission_df = pd.DataFrame({
        'sequence_id': sequence_ids,
        'gesture': predictions
    })
    
    return submission_df

def simulate_evaluation_api(test_data: pd.DataFrame, model_path: str,
                          feature_engineer, label_encoder, 
                          sensor_cols: Dict[str, List[str]]) -> List[str]:
    """
    Simulate the evaluation API by processing test data sequence by sequence.
    
    Args:
        test_data: Test data DataFrame
        model_path: Path to the trained model
        feature_engineer: Feature engineering object
        label_encoder: Label encoder for gesture predictions
        sensor_cols: Dictionary mapping sensor types to column names
        
    Returns:
        List of predictions
    """
    # Initialize evaluation API
    eval_api = CMIEvaluationAPI(model_path, feature_engineer, label_encoder)
    eval_api.set_sensor_columns(sensor_cols)
    
    predictions = []
    
    # Process each sequence individually (simulating the API)
    for seq_id in test_data['sequence_id'].unique():
        seq_data = test_data[test_data['sequence_id'] == seq_id].copy()
        
        # Validate sequence data
        if not eval_api.validate_sequence_data(seq_data):
            logger.warning(f"Invalid sequence data for {seq_id}")
            predictions.append("unknown_gesture")
            continue
        
        # Get sequence info
        seq_info = eval_api.get_sequence_info(seq_data)
        logger.debug(f"Processing sequence {seq_id}: {seq_info}")
        
        # Make prediction
        try:
            prediction = eval_api.predict_sequence(seq_data)
            predictions.append(prediction)
        except Exception as e:
            logger.error(f"Error predicting sequence {seq_id}: {str(e)}")
            predictions.append("unknown_gesture")
    
    return predictions
