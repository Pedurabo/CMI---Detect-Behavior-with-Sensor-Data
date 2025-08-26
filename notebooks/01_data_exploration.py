#!/usr/bin/env python3
"""
CMI - Detect Behavior with Sensor Data
Data Exploration and Analysis

This script explores the sensor data from the wrist-worn device to understand 
the patterns in BFRB (Body Focused Repetitive Behaviors) vs non-BFRB gestures.
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data.loader import CMIDataLoader
from utils.helpers import setup_logging, print_data_summary, plot_gesture_distribution

def main():
    """Main exploration function."""
    print("="*60)
    print("CMI - Detect Behavior with Sensor Data")
    print("Data Exploration and Analysis")
    print("="*60)
    
    # Initialize data loader
    data_loader = CMIDataLoader(data_path="data")
    
    # Load training data
    print("\n📊 Loading training data...")
    try:
        train_data = data_loader.load_train_data()
        print(f"✅ Training data loaded successfully!")
        print(f"   Shape: {train_data.shape}")
        print(f"   Memory usage: {train_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    except Exception as e:
        print(f"❌ Error loading training data: {str(e)}")
        return
    
    # Print data summary
    print("\n📋 Data Summary:")
    print_data_summary(train_data)
    
    # Get sensor columns
    print("\n🔍 Sensor Column Analysis:")
    sensor_cols = data_loader.get_sensor_columns()
    for sensor_type, columns in sensor_cols.items():
        print(f"   {sensor_type}: {len(columns)} columns")
    
    # Analyze gesture distribution
    print("\n🎯 Gesture Analysis:")
    gesture_counts = train_data['gesture'].value_counts()
    print(f"   Total unique gestures: {len(gesture_counts)}")
    print(f"   Most common gestures:")
    for gesture, count in gesture_counts.head(10).items():
        print(f"     {gesture}: {count}")
    
    # Add gesture categories and analyze
    print("\n📊 BFRB vs Non-BFRB Analysis:")
    train_data_with_categories = data_loader.add_gesture_category(train_data)
    category_counts = train_data_with_categories['gesture_category'].value_counts()
    print(f"   BFRB-like gestures: {category_counts.get('BFRB', 0)}")
    print(f"   Non-BFRB gestures: {category_counts.get('non-BFRB', 0)}")
    
    # Analyze body positions
    print("\n🧍 Body Position Analysis:")
    if 'orientation' in train_data.columns:
        orientation_counts = train_data['orientation'].value_counts()
        print(f"   Unique orientations: {len(orientation_counts)}")
        for orientation, count in orientation_counts.items():
            print(f"     {orientation}: {count}")
    
    # Analyze subjects
    print("\n👥 Subject Analysis:")
    subject_counts = train_data['subject'].value_counts()
    print(f"   Total subjects: {len(subject_counts)}")
    print(f"   Average sequences per subject: {subject_counts.mean():.1f}")
    print(f"   Min sequences per subject: {subject_counts.min()}")
    print(f"   Max sequences per subject: {subject_counts.max()}")
    
    # Check for missing data
    print("\n🔍 Missing Data Analysis:")
    missing_data = train_data.isnull().sum()
    missing_cols = missing_data[missing_data > 0]
    if len(missing_cols) > 0:
        print(f"   Columns with missing data: {len(missing_cols)}")
        for col, missing_count in missing_cols.head(10).items():
            print(f"     {col}: {missing_count} missing values")
    else:
        print("   ✅ No missing data found!")
    
    # Create visualizations
    print("\n📈 Creating visualizations...")
    try:
        # Create results directory if it doesn't exist
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Plot gesture distribution
        plot_gesture_distribution(train_data, save_path="results/gesture_distribution.png")
        print("   ✅ Gesture distribution plot saved")
        
        # Plot sensor data sample
        sample_sequence = train_data['sequence_id'].iloc[0]
        # Assuming plot_sensor_data_sample is defined elsewhere or will be added.
        # For now, commenting out as it's not in the original file.
        # plot_sensor_data_sample(train_data, sample_sequence, sensor_cols, 
        #                       save_path="results/sensor_data_sample.png")
        # print("   ✅ Sensor data sample plot saved")
        
    except Exception as e:
        print(f"   ⚠️  Error creating visualizations: {str(e)}")
    
    print("\n" + "="*60)
    print("🎉 Data exploration completed!")
    print("📁 Check the 'results' directory for visualizations")
    print("="*60)

if __name__ == "__main__":
    main()
