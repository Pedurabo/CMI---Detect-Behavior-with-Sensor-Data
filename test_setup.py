#!/usr/bin/env python3
"""
Simple test script to verify the CMI competition setup works with actual data.
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
from pathlib import Path

def test_data_loading():
    """Test if we can load the competition data."""
    print("Testing data loading...")
    
    # Check if data files exist
    data_dir = Path("data")
    train_file = data_dir / "train.csv"
    test_file = data_dir / "test.csv"
    
    if not train_file.exists():
        print(f"❌ Training data not found at {train_file}")
        return False
    
    if not test_file.exists():
        print(f"❌ Test data not found at {test_file}")
        return False
    
    print(f"✅ Training data found: {train_file}")
    print(f"✅ Test data found: {test_file}")
    
    # Try loading a small sample of the data
    try:
        print("\nLoading test data sample...")
        test_data = pd.read_csv(test_file, nrows=5)
        print(f"✅ Test data loaded successfully")
        print(f"   Shape: {test_data.shape}")
        print(f"   Columns: {list(test_data.columns[:10])}...")
        
        print("\nLoading training data sample...")
        train_data = pd.read_csv(train_file, nrows=5)
        print(f"✅ Training data loaded successfully")
        print(f"   Shape: {train_data.shape}")
        print(f"   Columns: {list(train_data.columns[:10])}...")
        
        # Check for gesture column in training data
        if 'gesture' in train_data.columns:
            print(f"✅ Gesture column found in training data")
            print(f"   Sample gestures: {train_data['gesture'].unique()}")
        else:
            print("❌ Gesture column not found in training data")
            
        return True
        
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return False

def test_sensor_columns():
    """Test if we can identify sensor columns correctly."""
    print("\nTesting sensor column identification...")
    
    try:
        test_file = Path("data/test.csv")
        test_data = pd.read_csv(test_file, nrows=1)
        
        # Check for different sensor types
        acc_cols = [col for col in test_data.columns if col.startswith('acc_')]
        rot_cols = [col for col in test_data.columns if col.startswith('rot_')]
        thm_cols = [col for col in test_data.columns if col.startswith('thm_')]
        tof_cols = [col for col in test_data.columns if col.startswith('tof_')]
        
        print(f"✅ Accelerometer columns: {len(acc_cols)} found")
        print(f"✅ Rotation columns: {len(rot_cols)} found")
        print(f"✅ Thermopile columns: {len(thm_cols)} found")
        print(f"✅ Time-of-flight columns: {len(tof_cols)} found")
        
        return True
        
    except Exception as e:
        print(f"❌ Error identifying sensor columns: {str(e)}")
        return False

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing module imports...")
    
    try:
        from src.data.loader import CMIDataLoader
        print("✅ CMIDataLoader imported successfully")
        
        from src.features.engineer import SensorFeatureEngineer
        print("✅ SensorFeatureEngineer imported successfully")
        
        from src.models.trainer import CMIModelTrainer
        print("✅ CMIModelTrainer imported successfully")
        
        from src.evaluation.metrics import CMIMetrics
        print("✅ CMIMetrics imported successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Error importing modules: {str(e)}")
        return False

def main():
    """Run all tests."""
    print("="*60)
    print("CMI Competition Setup Test")
    print("="*60)
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Sensor Columns", test_sensor_columns),
        ("Module Imports", test_imports),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} test failed")
    
    print(f"\n{'='*60}")
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your setup is ready for the competition.")
        print("\nNext steps:")
        print("1. Run: python notebooks/01_data_exploration.py")
        print("2. Run: python main.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    print("="*60)

if __name__ == "__main__":
    main()
