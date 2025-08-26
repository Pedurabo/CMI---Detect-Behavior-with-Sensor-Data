"""
Feature engineering for CMI - Detect Behavior with Sensor Data competition.
Extracts statistical, frequency domain, and time-domain features from sensor data.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft
from scipy.signal import find_peaks
from typing import Dict, List, Tuple, Optional
import logging
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters

logger = logging.getLogger(__name__)

class SensorFeatureEngineer:
    """
    Feature engineer for sensor data from wrist-worn device.
    
    Extracts features from:
    - IMU data (accelerometer, gyroscope, magnetometer)
    - Thermopile data (heat sensors)
    - Time-of-flight data (proximity sensors)
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_names = []
        
    def extract_statistical_features(self, data: pd.DataFrame, 
                                   sensor_cols: List[str]) -> pd.DataFrame:
        """
        Extract statistical features from sensor data.
        
        Args:
            data: DataFrame with sensor data
            sensor_cols: List of sensor column names
            
        Returns:
            DataFrame with statistical features
        """
        features = {}
        
        for col in sensor_cols:
            if col in data.columns:
                series = data[col].dropna()
                if len(series) > 0:
                    # Basic statistics
                    features[f'{col}_mean'] = series.mean()
                    features[f'{col}_std'] = series.std()
                    features[f'{col}_min'] = series.min()
                    features[f'{col}_max'] = series.max()
                    features[f'{col}_range'] = series.max() - series.min()
                    features[f'{col}_median'] = series.median()
                    features[f'{col}_q25'] = series.quantile(0.25)
                    features[f'{col}_q75'] = series.quantile(0.75)
                    features[f'{col}_iqr'] = series.quantile(0.75) - series.quantile(0.25)
                    
                    # Higher order moments
                    features[f'{col}_skewness'] = series.skew()
                    features[f'{col}_kurtosis'] = series.kurtosis()
                    
                    # Zero crossing rate
                    features[f'{col}_zero_crossings'] = np.sum(np.diff(np.signbit(series)) != 0)
                    
                    # Peak features
                    peaks, _ = find_peaks(series, height=series.mean())
                    features[f'{col}_peak_count'] = len(peaks)
                    if len(peaks) > 0:
                        features[f'{col}_peak_mean'] = series.iloc[peaks].mean()
                        features[f'{col}_peak_std'] = series.iloc[peaks].std()
                    else:
                        features[f'{col}_peak_mean'] = 0
                        features[f'{col}_peak_std'] = 0
                        
        return pd.DataFrame([features])
    
    def extract_frequency_features(self, data: pd.DataFrame, 
                                 sensor_cols: List[str]) -> pd.DataFrame:
        """
        Extract frequency domain features from sensor data.
        
        Args:
            data: DataFrame with sensor data
            sensor_cols: List of sensor column names
            
        Returns:
            DataFrame with frequency features
        """
        features = {}
        
        for col in sensor_cols:
            if col in data.columns:
                series = data[col].dropna()
                if len(series) > 1:
                    # FFT features
                    fft_vals = np.abs(fft(series))
                    fft_vals = fft_vals[:len(fft_vals)//2]  # Take only positive frequencies
                    
                    if len(fft_vals) > 0:
                        features[f'{col}_fft_mean'] = np.mean(fft_vals)
                        features[f'{col}_fft_std'] = np.std(fft_vals)
                        features[f'{col}_fft_max'] = np.max(fft_vals)
                        features[f'{col}_fft_energy'] = np.sum(fft_vals**2)
                        
                        # Dominant frequency
                        dominant_freq_idx = np.argmax(fft_vals)
                        features[f'{col}_dominant_freq'] = dominant_freq_idx
                        features[f'{col}_dominant_freq_magnitude'] = fft_vals[dominant_freq_idx]
                        
                        # Spectral centroid
                        freqs = np.arange(len(fft_vals))
                        features[f'{col}_spectral_centroid'] = np.sum(freqs * fft_vals) / np.sum(fft_vals)
                        
        return pd.DataFrame([features])
    
    def extract_imu_specific_features(self, data: pd.DataFrame, 
                                    imu_cols: List[str]) -> pd.DataFrame:
        """
        Extract IMU-specific features (magnitude, orientation, etc.).
        
        Args:
            data: DataFrame with IMU data
            imu_cols: List of IMU column names
            
        Returns:
            DataFrame with IMU-specific features
        """
        features = {}
        
        # Group IMU sensors by type
        accel_cols = [col for col in imu_cols if 'accel' in col.lower()]
        gyro_cols = [col for col in imu_cols if 'gyro' in col.lower()]
        mag_cols = [col for col in imu_cols if 'mag' in col.lower()]
        
        # Accelerometer magnitude
        if len(accel_cols) >= 3:
            accel_data = data[accel_cols].dropna()
            if len(accel_data) > 0:
                accel_magnitude = np.sqrt(accel_data[accel_cols[0]]**2 + 
                                        accel_data[accel_cols[1]]**2 + 
                                        accel_data[accel_cols[2]]**2)
                features['accel_magnitude_mean'] = accel_magnitude.mean()
                features['accel_magnitude_std'] = accel_magnitude.std()
                features['accel_magnitude_max'] = accel_magnitude.max()
                features['accel_magnitude_min'] = accel_magnitude.min()
        
        # Gyroscope magnitude
        if len(gyro_cols) >= 3:
            gyro_data = data[gyro_cols].dropna()
            if len(gyro_data) > 0:
                gyro_magnitude = np.sqrt(gyro_data[gyro_cols[0]]**2 + 
                                       gyro_data[gyro_cols[1]]**2 + 
                                       gyro_data[gyro_cols[2]]**2)
                features['gyro_magnitude_mean'] = gyro_magnitude.mean()
                features['gyro_magnitude_std'] = gyro_magnitude.std()
                features['gyro_magnitude_max'] = gyro_magnitude.max()
                features['gyro_magnitude_min'] = gyro_magnitude.min()
        
        # Magnetometer magnitude
        if len(mag_cols) >= 3:
            mag_data = data[mag_cols].dropna()
            if len(mag_data) > 0:
                mag_magnitude = np.sqrt(mag_data[mag_cols[0]]**2 + 
                                      mag_data[mag_cols[1]]**2 + 
                                      mag_data[mag_cols[2]]**2)
                features['mag_magnitude_mean'] = mag_magnitude.mean()
                features['mag_magnitude_std'] = mag_magnitude.std()
                features['mag_magnitude_max'] = mag_magnitude.max()
                features['mag_magnitude_min'] = mag_magnitude.min()
        
        return pd.DataFrame([features])
    
    def extract_thermopile_features(self, data: pd.DataFrame, 
                                  thermopile_cols: List[str]) -> pd.DataFrame:
        """
        Extract thermopile-specific features (heat patterns).
        
        Args:
            data: DataFrame with thermopile data
            thermopile_cols: List of thermopile column names
            
        Returns:
            DataFrame with thermopile features
        """
        features = {}
        
        if len(thermopile_cols) > 0:
            thermopile_data = data[thermopile_cols].dropna()
            if len(thermopile_data) > 0:
                # Overall heat statistics
                features['thermopile_mean'] = thermopile_data.mean().mean()
                features['thermopile_std'] = thermopile_data.std().mean()
                features['thermopile_max'] = thermopile_data.max().max()
                features['thermopile_min'] = thermopile_data.min().min()
                
                # Heat gradient features
                features['thermopile_range'] = features['thermopile_max'] - features['thermopile_min']
                
                # Heat consistency (variance across sensors)
                features['thermopile_sensor_variance'] = thermopile_data.var().mean()
                
                # Heat change rate
                if len(thermopile_data) > 1:
                    heat_diff = thermopile_data.diff().abs()
                    features['thermopile_change_rate'] = heat_diff.mean().mean()
        
        return pd.DataFrame([features])
    
    def extract_tof_features(self, data: pd.DataFrame, 
                           tof_cols: List[str]) -> pd.DataFrame:
        """
        Extract time-of-flight specific features (proximity patterns).
        
        Args:
            data: DataFrame with TOF data
            tof_cols: List of TOF column names
            
        Returns:
            DataFrame with TOF features
        """
        features = {}
        
        if len(tof_cols) > 0:
            tof_data = data[tof_cols].dropna()
            if len(tof_data) > 0:
                # Proximity statistics
                features['tof_mean'] = tof_data.mean().mean()
                features['tof_std'] = tof_data.std().mean()
                features['tof_max'] = tof_data.max().max()
                features['tof_min'] = tof_data.min().min()
                
                # Proximity range
                features['tof_range'] = features['tof_max'] - features['tof_min']
                
                # Proximity consistency
                features['tof_sensor_variance'] = tof_data.var().mean()
                
                # Proximity change rate
                if len(tof_data) > 1:
                    tof_diff = tof_data.diff().abs()
                    features['tof_change_rate'] = tof_diff.mean().mean()
        
        return pd.DataFrame([features])
    
    def extract_cross_sensor_features(self, data: pd.DataFrame, 
                                    sensor_cols: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Extract features that capture relationships between different sensors.
        
        Args:
            data: DataFrame with sensor data
            sensor_cols: Dictionary mapping sensor types to column names
            
        Returns:
            DataFrame with cross-sensor features
        """
        features = {}
        
        # Correlation between different sensor types
        if 'imu' in sensor_cols and 'thermopile' in sensor_cols:
            imu_data = data[sensor_cols['imu']].dropna()
            thermopile_data = data[sensor_cols['thermopile']].dropna()
            
            if len(imu_data) > 0 and len(thermopile_data) > 0:
                # Use mean values for correlation
                imu_mean = imu_data.mean(axis=1)
                thermopile_mean = thermopile_data.mean(axis=1)
                
                if len(imu_mean) > 1 and len(thermopile_mean) > 1:
                    min_len = min(len(imu_mean), len(thermopile_mean))
                    correlation = np.corrcoef(imu_mean[:min_len], thermopile_mean[:min_len])[0, 1]
                    features['imu_thermopile_correlation'] = correlation if not np.isnan(correlation) else 0
        
        if 'imu' in sensor_cols and 'tof' in sensor_cols:
            imu_data = data[sensor_cols['imu']].dropna()
            tof_data = data[sensor_cols['tof']].dropna()
            
            if len(imu_data) > 0 and len(tof_data) > 0:
                imu_mean = imu_data.mean(axis=1)
                tof_mean = tof_data.mean(axis=1)
                
                if len(imu_mean) > 1 and len(tof_mean) > 1:
                    min_len = min(len(imu_mean), len(tof_mean))
                    correlation = np.corrcoef(imu_mean[:min_len], tof_mean[:min_len])[0, 1]
                    features['imu_tof_correlation'] = correlation if not np.isnan(correlation) else 0
        
        return pd.DataFrame([features])
    
    def extract_all_features(self, data: pd.DataFrame, 
                           sensor_cols: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Extract all features from sensor data.
        
        Args:
            data: DataFrame with sensor data
            sensor_cols: Dictionary mapping sensor types to column names
            
        Returns:
            DataFrame with all extracted features
        """
        logger.info("Extracting features from sensor data...")
        
        all_features = []
        
        # Statistical features for all sensors
        all_sensor_cols = []
        for sensor_type, cols in sensor_cols.items():
            if sensor_type != 'metadata':
                all_sensor_cols.extend(cols)
        
        stat_features = self.extract_statistical_features(data, all_sensor_cols)
        all_features.append(stat_features)
        
        # Frequency features
        freq_features = self.extract_frequency_features(data, all_sensor_cols)
        all_features.append(freq_features)
        
        # IMU-specific features
        if 'imu' in sensor_cols:
            imu_features = self.extract_imu_specific_features(data, sensor_cols['imu'])
            all_features.append(imu_features)
        
        # Thermopile features
        if 'thermopile' in sensor_cols:
            thermopile_features = self.extract_thermopile_features(data, sensor_cols['thermopile'])
            all_features.append(thermopile_features)
        
        # TOF features
        if 'tof' in sensor_cols:
            tof_features = self.extract_tof_features(data, sensor_cols['tof'])
            all_features.append(tof_features)
        
        # Cross-sensor features
        cross_features = self.extract_cross_sensor_features(data, sensor_cols)
        all_features.append(cross_features)
        
        # Combine all features
        combined_features = pd.concat(all_features, axis=1)
        
        logger.info(f"Extracted {combined_features.shape[1]} features")
        return combined_features
