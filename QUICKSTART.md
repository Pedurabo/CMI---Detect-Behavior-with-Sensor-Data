# Quick Start Guide - CMI Competition

## 🚀 Get Started in 5 Minutes

### Step 1: Download Competition Data
```bash
# Install Kaggle CLI if you haven't already
pip install kaggle

# Download the competition data
kaggle competitions download -c cmi-detect-behavior-with-sensor-data

# Extract to data directory
unzip cmi-detect-behavior-with-sensor-data.zip -d data/
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Explore the Data
```bash
cd notebooks
python 01_data_exploration.py
```

This will:
- Load and analyze the training data
- Show gesture distributions
- Display sensor information
- Create visualizations in `results/` directory

### Step 4: Run the Full Pipeline
```bash
cd ..
python main.py
```

This will:
- Load and preprocess data
- Extract features from all sensor types
- Train multiple ML models
- Generate predictions
- Create submission file

## 📊 What You'll Get

After running the pipeline, you'll have:
- **Trained Models**: Saved in `models/` directory
- **Feature Analysis**: Comprehensive sensor feature extraction
- **Model Comparison**: Performance comparison of different algorithms
- **Submission File**: Ready-to-submit predictions in `results/submission.csv`
- **Logs**: Detailed training logs in `results/training.log`

## 🔧 Key Features

### Dynamic Gesture Discovery
The system automatically discovers BFRB vs non-BFRB gestures from your data:
- Analyzes gesture names to categorize them
- Handles the 8 BFRB + 10 non-BFRB gesture structure
- Updates evaluation metrics accordingly

### Comprehensive Feature Engineering
Extracts features from all sensor types:
- **IMU Features**: Acceleration, rotation, magnitude features
- **Thermopile Features**: Heat patterns and gradients
- **Time-of-Flight Features**: Proximity patterns and spatial features
- **Cross-Sensor Features**: Correlations between different sensors

### Multiple ML Models
Trains and compares:
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- SVM
- Logistic Regression

### Competition-Ready Evaluation
- Implements the exact competition metric
- Handles the evaluation API format
- Validates predictions against competition rules

## 📈 Expected Results

Based on the competition structure, you should expect:
- **~18 unique gestures** (8 BFRB + 10 non-BFRB)
- **~3,500 test sequences** (half with IMU-only data)
- **Custom macro F1 scoring** combining binary and multi-class metrics

## 🎯 Next Steps

1. **Analyze Results**: Check the data exploration output to understand your data
2. **Tune Models**: Adjust hyperparameters in `configs/config.yaml`
3. **Feature Engineering**: Modify feature extraction in `src/features/engineer.py`
4. **Model Selection**: Choose the best performing model for submission
5. **Submit**: Use the generated `results/submission.csv` file

## 🐛 Troubleshooting

### Common Issues

**"Data files not found"**
- Make sure you've downloaded and extracted the competition data to `data/`
- Check that `train.csv`, `test.csv`, and `sample_submission.csv` exist

**"No module named 'src'"**
- Run scripts from the project root directory
- Make sure you're in the correct directory

**Memory Issues**
- The data is large (~1.12 GB)
- Consider using a machine with at least 8GB RAM
- Enable memory optimization in `configs/config.yaml`

### Getting Help

1. Check the logs in `results/training.log`
2. Review the data exploration output
3. Verify your data files are in the correct format
4. Ensure all dependencies are installed

## 🏆 Competition Tips

1. **Start Simple**: Use the basic pipeline first, then optimize
2. **Focus on Features**: Sensor data requires good feature engineering
3. **Handle Missing Data**: Some sequences have sensor failures
4. **Consider IMU-Only**: Half the test set has only IMU data
5. **Validate Early**: Use cross-validation to avoid overfitting

Good luck with the competition! 🎉
