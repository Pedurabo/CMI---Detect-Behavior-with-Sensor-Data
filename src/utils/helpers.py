"""
Utility helper functions for CMI - Detect Behavior with Sensor Data competition.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json
import yaml

logger = logging.getLogger(__name__)

def setup_logging(level: str = 'INFO', log_file: Optional[str] = None):
    """
    Setup logging configuration.
    
    Args:
        level: Logging level
        log_file: Optional log file path
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )

def create_directories(base_path: str, dirs: List[str]):
    """
    Create directories if they don't exist.
    
    Args:
        base_path: Base directory path
        dirs: List of directory names to create
    """
    base = Path(base_path)
    for dir_name in dirs:
        (base / dir_name).mkdir(parents=True, exist_ok=True)

def save_config(config: Dict, filepath: str):
    """
    Save configuration to file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save the config
    """
    with open(filepath, 'w') as f:
        if filepath.endswith('.json'):
            json.dump(config, f, indent=2)
        elif filepath.endswith('.yaml') or filepath.endswith('.yml'):
            yaml.dump(config, f, default_flow_style=False)

def load_config(filepath: str) -> Dict:
    """
    Load configuration from file.
    
    Args:
        filepath: Path to the config file
        
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        if filepath.endswith('.json'):
            return json.load(f)
        elif filepath.endswith('.yaml') or filepath.endswith('.yml'):
            return yaml.safe_load(f)

def plot_gesture_distribution(df: pd.DataFrame, save_path: Optional[str] = None):
    """
    Plot distribution of gestures in the dataset.
    
    Args:
        df: DataFrame with gesture column
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(12, 6))
    
    # Count gestures
    gesture_counts = df['gesture'].value_counts()
    
    # Create bar plot
    plt.bar(range(len(gesture_counts)), gesture_counts.values)
    plt.xticks(range(len(gesture_counts)), gesture_counts.index, rotation=45, ha='right')
    plt.title('Distribution of Gestures in Dataset')
    plt.xlabel('Gesture')
    plt.ylabel('Count')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_sensor_data_sample(df: pd.DataFrame, sequence_id: str, 
                          sensor_cols: Dict[str, List[str]], 
                          save_path: Optional[str] = None):
    """
    Plot sample sensor data for a specific sequence.
    
    Args:
        df: DataFrame with sensor data
        sequence_id: Sequence ID to plot
        sensor_cols: Dictionary mapping sensor types to column names
        save_path: Optional path to save the plot
    """
    # Filter data for the sequence
    seq_data = df[df['sequence_id'] == sequence_id]
    
    if len(seq_data) == 0:
        logger.warning(f"No data found for sequence {sequence_id}")
        return
    
    # Create subplots for different sensor types
    fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(15, 4*len(sensor_cols)))
    if len(sensor_cols) == 1:
        axes = [axes]
    
    for i, (sensor_type, cols) in enumerate(sensor_cols.items()):
        if sensor_type == 'metadata':
            continue
            
        ax = axes[i]
        for col in cols:
            if col in seq_data.columns:
                ax.plot(seq_data[col], label=col, alpha=0.7)
        
        ax.set_title(f'{sensor_type.upper()} Sensor Data - Sequence {sequence_id}')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_feature_importance(model, feature_names: List[str], 
                          top_n: int = 20, save_path: Optional[str] = None):
    """
    Plot feature importance for a trained model.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to show
        save_path: Optional path to save the plot
    """
    if not hasattr(model, 'feature_importances_'):
        logger.warning("Model does not have feature_importances_ attribute")
        return
    
    # Get feature importance
    importance = model.feature_importances_
    
    # Create DataFrame
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    plt.figure(figsize=(10, 8))
    top_features = feature_importance_df.head(top_n)
    
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_confusion_matrix(y_true: List[str], y_pred: List[str], 
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix for predictions.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Optional path to save the plot
    """
    from sklearn.metrics import confusion_matrix
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Get unique labels
    labels = sorted(list(set(y_true + y_pred)))
    
    # Create plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def print_data_summary(df: pd.DataFrame):
    """
    Print a comprehensive summary of the dataset.
    
    Args:
        df: DataFrame to summarize
    """
    print("="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\nColumn Information:")
    for col in df.columns:
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        null_pct = (null_count / len(df)) * 100
        unique_count = df[col].nunique()
        
        print(f"  {col}:")
        print(f"    - Type: {dtype}")
        print(f"    - Null values: {null_count} ({null_pct:.1f}%)")
        print(f"    - Unique values: {unique_count}")
        
        if df[col].dtype in ['object', 'category']:
            print(f"    - Sample values: {list(df[col].value_counts().head(3).index)}")
        else:
            print(f"    - Range: [{df[col].min():.2f}, {df[col].max():.2f}]")
        print()
    
    print("="*60)

def get_memory_usage(df: pd.DataFrame) -> str:
    """
    Get memory usage of DataFrame in human-readable format.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        Memory usage string
    """
    memory_bytes = df.memory_usage(deep=True).sum()
    
    if memory_bytes < 1024:
        return f"{memory_bytes} B"
    elif memory_bytes < 1024**2:
        return f"{memory_bytes / 1024:.2f} KB"
    elif memory_bytes < 1024**3:
        return f"{memory_bytes / 1024**2:.2f} MB"
    else:
        return f"{memory_bytes / 1024**3:.2f} GB"

def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce memory usage of DataFrame by optimizing data types.
    
    Args:
        df: DataFrame to optimize
        
    Returns:
        Optimized DataFrame
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(f"Memory usage before optimization: {start_mem:.2f} MB")
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(f"Memory usage after optimization: {end_mem:.2f} MB")
    logger.info(f"Memory reduction: {100 * (start_mem - end_mem) / start_mem:.1f}%")
    
    return df

def create_submission_file(predictions: List[str], sequence_ids: List[str], 
                          output_path: str):
    """
    Create submission file in the required format.
    
    Args:
        predictions: List of predicted gestures
        sequence_ids: List of sequence IDs
        output_path: Path to save the submission file
    """
    submission_df = pd.DataFrame({
        'sequence_id': sequence_ids,
        'gesture': predictions
    })
    
    submission_df.to_csv(output_path, index=False)
    logger.info(f"Submission file saved to {output_path}")
    logger.info(f"Submission shape: {submission_df.shape}")
    
    # Print prediction distribution
    gesture_counts = submission_df['gesture'].value_counts()
    logger.info("Prediction distribution:")
    for gesture, count in gesture_counts.items():
        logger.info(f"  {gesture}: {count}")
