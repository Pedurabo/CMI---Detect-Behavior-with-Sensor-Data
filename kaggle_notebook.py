# CMI - Detect Behavior with Sensor Data
# Kaggle Competition Notebook
# Copy and paste this entire notebook into Kaggle

# ============================================================================
# IMPORTS
# ============================================================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("🚀 CMI Competition - Kaggle Notebook")
print("="*60)

# ============================================================================
# DATA LOADING
# ============================================================================
print("📚 Loading data...")

# Load training data
train_data = pd.read_csv('/kaggle/input/cmi-detect-behavior-with-sensor-data/train.csv')
print(f"✅ Training data: {train_data.shape[0]} rows, {train_data.shape[1]} columns")

# Load test data
test_data = pd.read_csv('/kaggle/input/cmi-detect-behavior-with-sensor-data/test.csv')
print(f"✅ Test data: {test_data.shape[0]} rows, {test_data.shape[1]} columns")

# Check gesture distribution in training data
if 'gesture' in train_data.columns:
    gesture_counts = train_data['gesture'].value_counts()
    print(f"\n📊 Training gesture distribution:")
    for gesture, count in gesture_counts.head(10).items():
        print(f"  {gesture}: {count}")

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
print("\n🔧 Extracting IMU features...")

def extract_imu_features(data):
    """Extract comprehensive IMU features from sensor data."""
    
    # IMU columns
    imu_cols = ['acc_x', 'acc_y', 'acc_z', 'rot_w', 'rot_x', 'rot_y', 'rot_z']
    
    # Group by sequence and extract features
    features = []
    sequences = data['sequence_id'].unique()
    print(f"Processing {len(sequences)} sequences...")
    
    for i, seq_id in enumerate(sequences):
        if i % 100 == 0:
            print(f"  Processed {i}/{len(sequences)} sequences")
            
        seq_data = data[data['sequence_id'] == seq_id]
        
        if len(seq_data) == 0:
            continue
            
        # Basic sequence info
        feat = {
            'sequence_id': seq_id,
            'sequence_length': len(seq_data),
            'subject': seq_data['subject'].iloc[0] if 'subject' in seq_data.columns else 0
        }
        
        # Add gesture if available (training data)
        if 'gesture' in seq_data.columns:
            feat['gesture'] = seq_data['gesture'].iloc[0]
        
        # IMU features for each sensor
        for col in imu_cols:
            if col in seq_data.columns:
                values = seq_data[col].dropna()
                
                if len(values) > 0:
                    # Statistical features
                    feat[f'{col}_mean'] = values.mean()
                    feat[f'{col}_std'] = values.std()
                    feat[f'{col}_min'] = values.min()
                    feat[f'{col}_max'] = values.max()
                    feat[f'{col}_range'] = values.max() - values.min()
                    feat[f'{col}_median'] = values.median()
                    feat[f'{col}_skew'] = values.skew() if len(values) > 2 else 0
                    feat[f'{col}_kurt'] = values.kurtosis() if len(values) > 2 else 0
                    feat[f'{col}_q25'] = values.quantile(0.25)
                    feat[f'{col}_q75'] = values.quantile(0.75)
                    feat[f'{col}_iqr'] = values.quantile(0.75) - values.quantile(0.25)
                    
                    # Additional features
                    feat[f'{col}_abs_mean'] = np.abs(values).mean()
                    feat[f'{col}_abs_std'] = np.abs(values).std()
                    feat[f'{col}_zero_crossings'] = np.sum(np.diff(np.signbit(values).astype(int)))
                else:
                    # Fill with zeros if no data
                    for suffix in ['mean', 'std', 'min', 'max', 'range', 'median', 'skew', 'kurt', 'q25', 'q75', 'iqr', 'abs_mean', 'abs_std', 'zero_crossings']:
                        feat[f'{col}_{suffix}'] = 0
        
        # Derived features
        if all(col in seq_data.columns for col in ['acc_x', 'acc_y', 'acc_z']):
            acc_x = seq_data['acc_x'].dropna()
            acc_y = seq_data['acc_y'].dropna()
            acc_z = seq_data['acc_z'].dropna()
            
            if len(acc_x) > 0 and len(acc_y) > 0 and len(acc_z) > 0:
                # Acceleration magnitude
                acc_magnitude = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
                feat['acc_magnitude_mean'] = acc_magnitude.mean()
                feat['acc_magnitude_std'] = acc_magnitude.std()
                feat['acc_magnitude_max'] = acc_magnitude.max()
                feat['acc_magnitude_min'] = acc_magnitude.min()
            else:
                feat['acc_magnitude_mean'] = 0
                feat['acc_magnitude_std'] = 0
                feat['acc_magnitude_max'] = 0
                feat['acc_magnitude_min'] = 0
        
        features.append(feat)
    
    feature_df = pd.DataFrame(features)
    print(f"✅ Extracted {feature_df.shape[1]} features for {feature_df.shape[0]} sequences")
    return feature_df

# Extract features from training data
train_features = extract_imu_features(train_data)

# Extract features from test data
test_features = extract_imu_features(test_data)

# ============================================================================
# DATA PREPARATION
# ============================================================================
print("\n📊 Preparing training data...")

# Filter sequences with gestures
train_features_with_gestures = train_features.dropna(subset=['gesture'])

if len(train_features_with_gestures) == 0:
    raise ValueError("No training data with gestures found!")

# Encode gestures
gesture_encoder = LabelEncoder()
y = gesture_encoder.fit_transform(train_features_with_gestures['gesture'])

# Prepare feature matrix (exclude non-feature columns)
exclude_cols = ['sequence_id', 'gesture', 'subject']
feature_cols = [col for col in train_features_with_gestures.columns if col not in exclude_cols]
X = train_features_with_gestures[feature_cols].fillna(0)

print(f"📊 Training matrix: {X.shape}, Classes: {len(np.unique(y))}")
print(f"Feature columns: {len(feature_cols)}")

# ============================================================================
# MODEL TRAINING
# ============================================================================
print("\n🤖 Training models...")

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Train Random Forest
print("  Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_score = rf_model.score(X_val_scaled, y_val)

# Train XGBoost
print("  Training XGBoost...")
xgb_model = xgb.XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')
xgb_model.fit(X_train_scaled, y_train)
xgb_score = xgb_model.score(X_val_scaled, y_val)

# Train LightGBM
print("  Training LightGBM...")
lgb_model = lgb.LGBMClassifier(n_estimators=200, random_state=42, verbose=-1)
lgb_model.fit(X_train_scaled, y_train)
lgb_score = lgb_model.score(X_val_scaled, y_val)

# Store models
models = {
    'rf': rf_model,
    'xgb': xgb_model,
    'lgb': lgb_model
}

scores = {
    'rf': rf_score,
    'xgb': xgb_score,
    'lgb': lgb_score
}

print(f"\n📊 Model Performance:")
for model_name, score in scores.items():
    print(f"  {model_name.upper()}: {score:.4f}")

# ============================================================================
# PREDICTIONS
# ============================================================================
print("\n🔮 Making predictions on test data...")

# Prepare test features
test_feature_cols = [col for col in test_features.columns if col not in ['sequence_id', 'subject']]
X_test = test_features[test_feature_cols].fillna(0)

# Ensure same columns as training
missing_cols = set(feature_cols) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0
X_test = X_test[feature_cols]

# Scale features
X_test_scaled = scaler.transform(X_test)

# Make ensemble predictions
predictions = {}
for model_name, model in models.items():
    pred = model.predict(X_test_scaled)
    predictions[model_name] = pred

# Ensemble prediction (majority vote)
ensemble_pred = []
for i in range(len(X_test)):
    votes = [predictions[model][i] for model in models.keys()]
    ensemble_pred.append(max(set(votes), key=votes.count))

# Convert back to gesture names
predicted_gestures = gesture_encoder.inverse_transform(ensemble_pred)

# ============================================================================
# SUBMISSION
# ============================================================================
print("\n📝 Creating submission...")

# Create submission DataFrame
submission = pd.DataFrame({
    'sequence_id': test_features['sequence_id'],
    'gesture': predicted_gestures
})

# Save submission
submission.to_csv('submission.csv', index=False)

print(f"✅ Submission saved as 'submission.csv'")
print(f"📊 Made {len(predicted_gestures)} predictions")
print(f"🎯 Sample predictions: {predicted_gestures[:5]}")

# Print gesture distribution
gesture_counts = pd.Series(predicted_gestures).value_counts()
print(f"\n📈 Predicted gesture distribution:")
for gesture, count in gesture_counts.head(10).items():
    print(f"  {gesture}: {count}")

# Display submission preview
print(f"\n📋 Submission preview:")
print(submission.head(10))

print("\n" + "="*60)
print("🎉 COMPETITION PIPELINE COMPLETED!")
print("📁 Submission file: submission.csv")
print("="*60)
