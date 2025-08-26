"""
Model trainer for CMI - Detect Behavior with Sensor Data competition.
Handles training, validation, and evaluation of various ML models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib
from typing import Dict, List, Tuple, Optional, Any
import logging
import warnings
warnings.filterwarnings('ignore')

from ..evaluation.metrics import CMIMetrics

logger = logging.getLogger(__name__)

class CMIModelTrainer:
    """
    Model trainer for CMI competition.
    
    Supports multiple algorithms:
    - Random Forest
    - XGBoost
    - LightGBM
    - CatBoost
    - SVM
    - Logistic Regression
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the model trainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.metrics = CMIMetrics()
        self.best_model = None
        self.best_score = 0
        
    def get_model_configs(self) -> Dict[str, Dict]:
        """
        Get model configurations for different algorithms.
        
        Returns:
            Dictionary with model configurations
        """
        return {
            'random_forest': {
                'model': RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    n_jobs=-1
                ),
                'name': 'Random Forest'
            },
            'xgboost': {
                'model': xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.random_state,
                    n_jobs=-1
                ),
                'name': 'XGBoost'
            },
            'lightgbm': {
                'model': lgb.LGBMClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1
                ),
                'name': 'LightGBM'
            },
            'catboost': {
                'model': CatBoostClassifier(
                    iterations=200,
                    depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    verbose=False
                ),
                'name': 'CatBoost'
            },
            'svm': {
                'model': SVC(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    random_state=self.random_state,
                    probability=True
                ),
                'name': 'SVM'
            },
            'logistic_regression': {
                'model': LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    random_state=self.random_state,
                    n_jobs=-1
                ),
                'name': 'Logistic Regression'
            }
        }
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, 
                    test_size: float = 0.2) -> Tuple:
        """
        Prepare data for training and validation.
        
        Args:
            X: Feature matrix
            y: Target labels
            test_size: Fraction of data for validation
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        from sklearn.model_selection import train_test_split
        
        # Handle missing values
        X = X.fillna(0)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, 
            stratify=y
        )
        
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Validation set size: {len(X_val)}")
        
        return X_train, X_val, y_train, y_val
    
    def train_single_model(self, model_name: str, X_train: pd.DataFrame, 
                          y_train: pd.Series, X_val: pd.DataFrame, 
                          y_val: pd.Series) -> Dict:
        """
        Train a single model and evaluate it.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Dictionary with training results
        """
        configs = self.get_model_configs()
        
        if model_name not in configs:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = configs[model_name]
        model = config['model']
        
        logger.info(f"Training {config['name']}...")
        
        # Create pipeline with scaling for models that need it
        if model_name in ['svm', 'logistic_regression']:
            scaler = StandardScaler()
            pipeline = Pipeline([
                ('scaler', scaler),
                ('classifier', model)
            ])
        else:
            pipeline = Pipeline([
                ('classifier', model)
            ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_val)
        
        # Calculate metrics
        final_score = self.metrics.calculate_final_score(y_val.tolist(), y_pred.tolist())
        
        # Store model
        self.models[model_name] = pipeline
        
        results = {
            'model_name': config['name'],
            'final_score': final_score,
            'predictions': y_pred,
            'pipeline': pipeline
        }
        
        logger.info(f"{config['name']} Final Score: {final_score:.4f}")
        
        return results
    
    def train_all_models(self, X: pd.DataFrame, y: pd.Series, 
                        test_size: float = 0.2) -> Dict:
        """
        Train all models and compare their performance.
        
        Args:
            X: Feature matrix
            y: Target labels
            test_size: Fraction of data for validation
            
        Returns:
            Dictionary with results for all models
        """
        # Prepare data
        X_train, X_val, y_train, y_val = self.prepare_data(X, y, test_size)
        
        # Train all models
        results = {}
        configs = self.get_model_configs()
        
        for model_name in configs.keys():
            try:
                result = self.train_single_model(
                    model_name, X_train, y_train, X_val, y_val
                )
                results[model_name] = result
                
                # Update best model
                if result['final_score'] > self.best_score:
                    self.best_score = result['final_score']
                    self.best_model = model_name
                    
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        # Print summary
        self.print_results_summary(results)
        
        return results
    
    def cross_validate_model(self, model_name: str, X: pd.DataFrame, 
                           y: pd.Series, cv_folds: int = 5) -> Dict:
        """
        Perform cross-validation for a specific model.
        
        Args:
            model_name: Name of the model to validate
            X: Feature matrix
            y: Target labels
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with cross-validation results
        """
        configs = self.get_model_configs()
        
        if model_name not in configs:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = configs[model_name]
        model = config['model']
        
        logger.info(f"Cross-validating {config['name']} with {cv_folds} folds...")
        
        # Create pipeline
        if model_name in ['svm', 'logistic_regression']:
            scaler = StandardScaler()
            pipeline = Pipeline([
                ('scaler', scaler),
                ('classifier', model)
            ])
        else:
            pipeline = Pipeline([
                ('classifier', model)
            ])
        
        # Custom scoring function for our metric
        def custom_scorer(estimator, X, y):
            y_pred = estimator.predict(X)
            return self.metrics.calculate_final_score(y.tolist(), y_pred.tolist())
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            pipeline, X, y, cv=cv_folds, scoring=custom_scorer, n_jobs=-1
        )
        
        results = {
            'model_name': config['name'],
            'cv_scores': cv_scores,
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'min_score': cv_scores.min(),
            'max_score': cv_scores.max()
        }
        
        logger.info(f"{config['name']} CV Results:")
        logger.info(f"  Mean Score: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        logger.info(f"  Score Range: [{results['min_score']:.4f}, {results['max_score']:.4f}]")
        
        return results
    
    def hyperparameter_tuning(self, model_name: str, X: pd.DataFrame, 
                            y: pd.Series, param_grid: Dict) -> Dict:
        """
        Perform hyperparameter tuning using grid search.
        
        Args:
            model_name: Name of the model to tune
            X: Feature matrix
            y: Target labels
            param_grid: Parameter grid for tuning
            
        Returns:
            Dictionary with tuning results
        """
        from sklearn.model_selection import GridSearchCV
        
        configs = self.get_model_configs()
        
        if model_name not in configs:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = configs[model_name]
        model = config['model']
        
        logger.info(f"Tuning hyperparameters for {config['name']}...")
        
        # Create pipeline
        if model_name in ['svm', 'logistic_regression']:
            scaler = StandardScaler()
            pipeline = Pipeline([
                ('scaler', scaler),
                ('classifier', model)
            ])
            # Update parameter grid for pipeline
            param_grid = {f'classifier__{k}': v for k, v in param_grid.items()}
        else:
            pipeline = Pipeline([
                ('classifier', model)
            ])
            param_grid = {f'classifier__{k}': v for k, v in param_grid.items()}
        
        # Custom scoring function
        def custom_scorer(estimator, X, y):
            y_pred = estimator.predict(X)
            return self.metrics.calculate_final_score(y.tolist(), y_pred.tolist())
        
        # Grid search
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring=custom_scorer, 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }
        
        logger.info(f"Best parameters: {results['best_params']}")
        logger.info(f"Best score: {results['best_score']:.4f}")
        
        return results
    
    def print_results_summary(self, results: Dict):
        """
        Print a summary of all model results.
        
        Args:
            results: Dictionary with model results
        """
        logger.info("\n" + "="*50)
        logger.info("MODEL COMPARISON SUMMARY")
        logger.info("="*50)
        
        # Sort models by score
        sorted_results = sorted(
            results.items(), 
            key=lambda x: x[1]['final_score'], 
            reverse=True
        )
        
        for i, (model_name, result) in enumerate(sorted_results):
            logger.info(f"{i+1}. {result['model_name']}: {result['final_score']:.4f}")
        
        logger.info(f"\nBest Model: {sorted_results[0][1]['model_name']}")
        logger.info(f"Best Score: {sorted_results[0][1]['final_score']:.4f}")
        logger.info("="*50)
    
    def save_model(self, model_name: str, filepath: str):
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filepath: Path to save the model
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        joblib.dump(self.models[model_name], filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, model_name: str, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            model_name: Name for the loaded model
            filepath: Path to the saved model
        """
        self.models[model_name] = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using a trained model.
        
        Args:
            model_name: Name of the model to use
            X: Feature matrix
            
        Returns:
            Array of predictions
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        # Handle missing values
        X = X.fillna(0)
        
        return self.models[model_name].predict(X)
    
    def predict_proba(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities using a trained model.
        
        Args:
            model_name: Name of the model to use
            X: Feature matrix
            
        Returns:
            Array of prediction probabilities
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        # Handle missing values
        X = X.fillna(0)
        
        return self.models[model_name].predict_proba(X)
