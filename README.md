# CMI - Detect Behavior with Sensor Data

## Competition Overview
This project addresses the Child Mind Institute's competition to predict Body Focused Repetitive Behaviors (BFRBs) from wrist-worn sensor data. The goal is to distinguish between BFRB-like behaviors (hair pulling, skin picking, etc.) and non-BFRB everyday gestures using data from IMU, thermopile, and time-of-flight sensors.

## Problem Statement
- **Binary Classification**: BFRB-like vs non-BFRB-like gestures
- **Multi-class Classification**: Specific gesture types (8 BFRB + 10 non-BFRB gestures)
- **Sensor Data**: IMU (motion), thermopiles (heat), time-of-flight (proximity)
- **Evaluation**: Custom macro F1 metric combining binary and multi-class F1 scores

## Data Structure
The competition provides sensor data from the Helios wrist-worn device with:

### Sensor Types
- **1x IMU (BNO080/BNO085)**: Accelerometer, gyroscope, and magnetometer data
  - `acc_[x/y/z]`: Linear acceleration in m/s²
  - `rot_[w/x/y/z]`: 3D orientation data (quaternions)
- **5x Thermopile Sensors (MLX90632)**: Non-contact temperature sensors
  - `thm_[1-5]`: Temperature readings in degrees Celsius
- **5x Time-of-Flight Sensors (VL53L7CX)**: Distance measurement sensors
  - `tof_[1-5]_v[0-63]`: 64 pixels per sensor in 8x8 grid (0-254 range)

### Data Files
- `train.csv` / `test.csv`: Main sensor data with metadata
- `train_demographics.csv` / `test_demographics.csv`: Participant information
- `sample_submission.csv`: Submission format template

### Key Columns
- `row_id`: Unique row identifier
- `sequence_id`: Batch of sensor data (one gesture per sequence)
- `sequence_type`: Target or non-target gesture (train only)
- `sequence_counter`: Row counter within sequence
- `subject`: Participant ID
- `gesture`: Target column - gesture description (train only)
- `orientation`: Subject's body position during sequence
- `behavior`: Current phase description

## Project Structure
```
├── data/                   # Data files (not included in repo)
├── notebooks/             # Analysis scripts
│   └── 01_data_exploration.py
├── src/                   # Source code
│   ├── data/             # Data loading and preprocessing
│   ├── features/         # Feature engineering
│   ├── models/           # Model implementations
│   ├── evaluation/       # Evaluation metrics
│   └── utils/            # Utility functions
├── configs/              # Configuration files
├── models/               # Saved model files
├── results/              # Results and submissions
└── requirements.txt      # Python dependencies
```

## Key Features
- **Dynamic Gesture Discovery**: Automatically discovers BFRB vs non-BFRB gestures from data
- **Comprehensive Feature Engineering**: Statistical, frequency, and domain-specific features
- **Multiple ML Models**: Random Forest, XGBoost, LightGBM, CatBoost, SVM, Logistic Regression
- **Custom Evaluation Metrics**: Implements the competition's macro F1 scoring
- **Evaluation API Support**: Handles the competition's sequence-by-sequence evaluation

## Evaluation Metric
Final Score = (Binary F1 + Macro F1) / 2
- **Binary F1**: BFRB vs non-BFRB classification
- **Macro F1**: Multi-class gesture classification (non-target collapsed)

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Competition Data
```bash
kaggle competitions download -c cmi-detect-behavior-with-sensor-data
unzip cmi-detect-behavior-with-sensor-data.zip -d data/
```

### 3. Run Data Exploration
```bash
cd notebooks
python 01_data_exploration.py
```

### 4. Train Models
```bash
python main.py
```

### 5. Generate Submission
The pipeline automatically creates submission files in the `results/` directory.

## Competition Timeline
- **Entry Deadline**: August 26, 2025
- **Final Submission**: September 2, 2025

## Prizes
- 1st Place: $15,000
- 2nd Place: $10,000
- 3rd Place: $8,000
- 4th Place: $7,000
- 5th-6th Place: $5,000 each

## Important Notes
- **Hidden Test Set**: ~3,500 sequences with IMU-only data for half
- **Missing Data**: Known sensor communication failures in some sequences
- **Evaluation API**: Test data served one sequence at a time
- **Gesture Categories**: Will be discovered from actual training data

## Next Steps
1. **Data Analysis**: Explore actual gesture names and patterns
2. **Feature Engineering**: Optimize feature extraction for sensor types
3. **Model Tuning**: Hyperparameter optimization and ensemble methods
4. **Cross-Validation**: Robust model evaluation
5. **Submission**: Generate and validate final predictions
