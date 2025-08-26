#!/usr/bin/env python3
"""
CMI - Setup Validation
Simple script to validate the data and setup
"""

import pandas as pd
import numpy as np
import os

def validate_setup():
    """Validate the CMI competition setup."""
    print("🔍 CMI Setup Validation")
    print("="*50)
    
    # Check if data files exist
    print("📁 Checking data files...")
    data_files = [
        "data/train.csv",
        "data/test.csv", 
        "data/sample_submission.csv"
    ]
    
    for file_path in data_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✅ {file_path} - {size:.1f} MB")
        else:
            print(f"❌ {file_path} - NOT FOUND")
    
    # Try to load small samples
    print("\n📊 Testing data loading...")
    try:
        # Load small sample of training data
        train_sample = pd.read_csv("data/train.csv", nrows=100)
        print(f"✅ Training sample loaded: {train_sample.shape}")
        print(f"   Columns: {list(train_sample.columns[:10])}")
        
        if 'gesture' in train_sample.columns:
            gestures = train_sample['gesture'].value_counts()
            print(f"   Gestures found: {len(gestures)}")
            print(f"   Sample gestures: {list(gestures.index[:5])}")
        
        # Load small sample of test data
        test_sample = pd.read_csv("data/test.csv", nrows=50)
        print(f"✅ Test sample loaded: {test_sample.shape}")
        
        # Check for IMU columns
        imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
        available_imu = [col for col in imu_cols if col in train_sample.columns]
        print(f"✅ IMU columns found: {len(available_imu)}/{len(imu_cols)}")
        print(f"   Available: {available_imu}")
        
        # Check sequence structure
        if 'sequence_id' in train_sample.columns:
            sequences = train_sample['sequence_id'].unique()
            print(f"✅ Sequences found: {len(sequences)}")
            print(f"   Sample sequence IDs: {list(sequences[:5])}")
        
        print("\n🎉 Setup validation successful!")
        print("✅ Ready to run the sampled pipeline")
        
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        print("❌ Setup validation failed")
    
    print("="*50)

if __name__ == "__main__":
    validate_setup()
