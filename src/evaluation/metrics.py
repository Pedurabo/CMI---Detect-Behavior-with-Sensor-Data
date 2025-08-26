"""
Evaluation metrics for CMI - Detect Behavior with Sensor Data competition.
Implements the custom macro F1 metric that combines binary and multi-class F1 scores.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report
from typing import Dict, List, Tuple, Union
import logging

logger = logging.getLogger(__name__)

class CMIMetrics:
    """
    Custom evaluation metrics for CMI competition.
    
    The final score is the average of:
    1. Binary F1: BFRB vs non-BFRB classification
    2. Macro F1: Multi-class gesture classification (non-target collapsed)
    """
    
    def __init__(self, train_data: pd.DataFrame = None):
        """
        Initialize the metrics calculator.
        
        Args:
            train_data: Training data to discover gesture categories
        """
        self.bfrb_gestures = []
        self.non_bfrb_gestures = []
        
        if train_data is not None:
            self._discover_gesture_categories(train_data)
    
    def _discover_gesture_categories(self, train_data: pd.DataFrame):
        """
        Discover BFRB and non-BFRB gestures from training data.
        
        Args:
            train_data: Training data with gesture column
        """
        unique_gestures = train_data['gesture'].unique()
        logger.info(f"Discovering gesture categories from {len(unique_gestures)} unique gestures")
        
        # This is a placeholder logic - should be updated based on actual gesture names
        # The competition mentions 8 BFRB-like and 10 non-BFRB-like gestures
        for gesture in unique_gestures:
            if any(keyword in gesture.lower() for keyword in ['hair', 'skin', 'scratch', 'pinch']):
                self.bfrb_gestures.append(gesture)
            else:
                self.non_bfrb_gestures.append(gesture)
        
        logger.info(f"Discovered {len(self.bfrb_gestures)} BFRB gestures and {len(self.non_bfrb_gestures)} non-BFRB gestures")
    
    def set_gesture_categories(self, bfrb_gestures: List[str], non_bfrb_gestures: List[str]):
        """
        Manually set gesture categories.
        
        Args:
            bfrb_gestures: List of BFRB gesture names
            non_bfrb_gestures: List of non-BFRB gesture names
        """
        self.bfrb_gestures = bfrb_gestures
        self.non_bfrb_gestures = non_bfrb_gestures
        logger.info(f"Set {len(self.bfrb_gestures)} BFRB gestures and {len(self.non_bfrb_gestures)} non-BFRB gestures")
    
    def get_gesture_category(self, gesture: str) -> str:
        """
        Get the category of a gesture (bfrb or non_bfrb).
        
        Args:
            gesture: Gesture name
            
        Returns:
            'bfrb' or 'non_bfrb'
        """
        if gesture in self.bfrb_gestures:
            return 'bfrb'
        elif gesture in self.non_bfrb_gestures:
            return 'non_bfrb'
        else:
            raise ValueError(f"Unknown gesture: {gesture}")
    
    def convert_to_binary_labels(self, gestures: List[str]) -> List[str]:
        """
        Convert gesture labels to binary labels (bfrb vs non_bfrb).
        
        Args:
            gestures: List of gesture names
            
        Returns:
            List of binary labels
        """
        return [self.get_gesture_category(gesture) for gesture in gestures]
    
    def convert_to_macro_labels(self, gestures: List[str]) -> List[str]:
        """
        Convert gesture labels to macro labels (individual BFRB gestures + collapsed non-BFRB).
        
        Args:
            gestures: List of gesture names
            
        Returns:
            List of macro labels
        """
        macro_labels = []
        for gesture in gestures:
            if gesture in self.bfrb_gestures:
                macro_labels.append(gesture)
            else:
                macro_labels.append('non_target')
        return macro_labels
    
    def calculate_binary_f1(self, y_true: List[str], y_pred: List[str]) -> float:
        """
        Calculate binary F1 score (BFRB vs non-BFRB).
        
        Args:
            y_true: True gesture names
            y_pred: Predicted gesture names
            
        Returns:
            Binary F1 score
        """
        y_true_binary = self.convert_to_binary_labels(y_true)
        y_pred_binary = self.convert_to_binary_labels(y_pred)
        
        # Calculate F1 score for 'bfrb' class
        binary_f1 = f1_score(y_true_binary, y_pred_binary, pos_label='bfrb', average='binary')
        
        logger.info(f"Binary F1 Score: {binary_f1:.4f}")
        return binary_f1
    
    def calculate_macro_f1(self, y_true: List[str], y_pred: List[str]) -> float:
        """
        Calculate macro F1 score (multi-class with non-target collapsed).
        
        Args:
            y_true: True gesture names
            y_pred: Predicted gesture names
            
        Returns:
            Macro F1 score
        """
        y_true_macro = self.convert_to_macro_labels(y_true)
        y_pred_macro = self.convert_to_macro_labels(y_pred)
        
        # Get unique labels for macro F1 calculation
        unique_labels = list(set(y_true_macro + y_pred_macro))
        
        # Calculate macro F1 score
        macro_f1 = f1_score(y_true_macro, y_pred_macro, labels=unique_labels, average='macro')
        
        logger.info(f"Macro F1 Score: {macro_f1:.4f}")
        return macro_f1
    
    def calculate_final_score(self, y_true: List[str], y_pred: List[str]) -> float:
        """
        Calculate the final competition score.
        
        Args:
            y_true: True gesture names
            y_pred: Predicted gesture names
            
        Returns:
            Final score (average of binary and macro F1)
        """
        binary_f1 = self.calculate_binary_f1(y_true, y_pred)
        macro_f1 = self.calculate_macro_f1(y_true, y_pred)
        
        final_score = (binary_f1 + macro_f1) / 2
        
        logger.info(f"Final Score: {final_score:.4f}")
        logger.info(f"  - Binary F1: {binary_f1:.4f}")
        logger.info(f"  - Macro F1: {macro_f1:.4f}")
        
        return final_score
    
    def get_detailed_report(self, y_true: List[str], y_pred: List[str]) -> Dict:
        """
        Get detailed evaluation report.
        
        Args:
            y_true: True gesture names
            y_pred: Predicted gesture names
            
        Returns:
            Dictionary with detailed metrics
        """
        # Binary classification report
        y_true_binary = self.convert_to_binary_labels(y_true)
        y_pred_binary = self.convert_to_binary_labels(y_pred)
        
        binary_report = classification_report(y_true_binary, y_pred_binary, 
                                            target_names=['non_bfrb', 'bfrb'],
                                            output_dict=True)
        
        # Macro classification report
        y_true_macro = self.convert_to_macro_labels(y_true)
        y_pred_macro = self.convert_to_macro_labels(y_pred)
        
        # Get unique labels for macro report
        unique_labels = sorted(list(set(y_true_macro + y_pred_macro)))
        target_names = unique_labels
        
        macro_report = classification_report(y_true_macro, y_pred_macro,
                                           target_names=target_names,
                                           output_dict=True)
        
        # Calculate final score
        final_score = self.calculate_final_score(y_true, y_pred)
        
        return {
            'final_score': final_score,
            'binary_f1': binary_report['bfrb']['f1-score'],
            'macro_f1': macro_report['macro avg']['f1-score'],
            'binary_report': binary_report,
            'macro_report': macro_report,
            'gesture_accuracy': {
                gesture: macro_report.get(gesture, {}).get('f1-score', 0)
                for gesture in self.bfrb_gestures
            }
        }
    
    def validate_predictions(self, y_pred: List[str]) -> bool:
        """
        Validate that all predicted gestures are valid.
        
        Args:
            y_pred: Predicted gesture names
            
        Returns:
            True if all predictions are valid
        """
        valid_gestures = self.bfrb_gestures + self.non_bfrb_gestures
        
        for gesture in y_pred:
            if gesture not in valid_gestures:
                logger.error(f"Invalid gesture prediction: {gesture}")
                return False
        
        return True
    
    def get_gesture_distribution(self, gestures: List[str]) -> Dict[str, int]:
        """
        Get distribution of gestures.
        
        Args:
            gestures: List of gesture names
            
        Returns:
            Dictionary with gesture counts
        """
        return pd.Series(gestures).value_counts().to_dict()
    
    def analyze_errors(self, y_true: List[str], y_pred: List[str]) -> Dict:
        """
        Analyze prediction errors.
        
        Args:
            y_true: True gesture names
            y_pred: Predicted gesture names
            
        Returns:
            Dictionary with error analysis
        """
        errors = []
        for i, (true_gesture, pred_gesture) in enumerate(zip(y_true, y_pred)):
            if true_gesture != pred_gesture:
                errors.append({
                    'index': i,
                    'true': true_gesture,
                    'predicted': pred_gesture,
                    'true_category': self.get_gesture_category(true_gesture),
                    'pred_category': self.get_gesture_category(pred_gesture),
                    'category_error': self.get_gesture_category(true_gesture) != self.get_gesture_category(pred_gesture)
                })
        
        # Analyze error patterns
        category_errors = [e for e in errors if e['category_error']]
        gesture_errors = [e for e in errors if not e['category_error']]
        
        return {
            'total_errors': len(errors),
            'category_errors': len(category_errors),
            'gesture_errors': len(gesture_errors),
            'error_rate': len(errors) / len(y_true),
            'category_error_rate': len(category_errors) / len(y_true),
            'gesture_error_rate': len(gesture_errors) / len(y_true),
            'confusion_matrix': pd.crosstab(
                [self.get_gesture_category(g) for g in y_true],
                [self.get_gesture_category(g) for g in y_pred]
            )
        }
