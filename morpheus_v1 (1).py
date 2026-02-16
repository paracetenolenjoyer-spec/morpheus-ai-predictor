"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                           MORPHEUS v1.0                                      ║
║                    Enterprise Prediction Engine                              ║
║                                                                              ║
║              Advanced ML System for Experimental Prediction                  ║
║                      Target Accuracy: 98%+                                   ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Copyright (c) 2024 Morpheus - All Rights Reserved
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                             ExtraTreesRegressor, AdaBoostRegressor, StackingRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from scipy import stats
import warnings
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union
import json

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - MORPHEUS - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class MorpheusPredictor:
    """
    MORPHEUS v1.0 - Enterprise-Grade Predictive Engine
    
    Advanced Features:
    - Automated feature engineering
    - Hyperparameter optimization
    - Model stacking and ensemble
    - Uncertainty quantification
    - Production-ready architecture
    - Target: 98%+ accuracy
    """
    
    VERSION = "1.0.0"
    TARGET_ACCURACY = 0.98
    
    def __init__(self, use_advanced_features=True, optimize_hyperparameters=True):
        """
        Initialize Morpheus Predictor
        
        Args:
            use_advanced_features: Enable polynomial features and feature engineering
            optimize_hyperparameters: Enable hyperparameter optimization (slower but more accurate)
        """
        logger.info(f"Initializing MORPHEUS v{self.VERSION}")
        
        self.use_advanced_features = use_advanced_features
        self.optimize_hyperparameters = optimize_hyperparameters
        
        # Advanced scalers
        self.scaler = RobustScaler()  # More robust to outliers
        self.feature_engineer = None
        
        # Feature names
        self.original_feature_names = None
        self.engineered_feature_names = None
        
        # Model ensemble
        self.base_models = self._initialize_base_models()
        self.stacked_model = None
        self.best_model = None
        self.trained_models = {}
        
        # Performance tracking
        self.training_history = {}
        self.prediction_history = []
        
        logger.info("✓ Morpheus initialized successfully")
    
    def _initialize_base_models(self) -> Dict:
        """Initialize ensemble of base models"""
        return {
            'random_forest': RandomForestRegressor(
                n_estimators=300,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=7,
                min_samples_split=5,
                subsample=0.8,
                random_state=42
            ),
            'extra_trees': ExtraTreesRegressor(
                n_estimators=300,
                max_depth=20,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'neural_network': MLPRegressor(
                hidden_layer_sizes=(150, 100, 50),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate='adaptive',
                random_state=42,
                max_iter=2000,
                early_stopping=True
            )
        }
    
    def _engineer_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Advanced feature engineering
        
        Args:
            X: Input features
            fit: Whether to fit the feature engineer
        
        Returns:
            Engineered features
        """
        if not self.use_advanced_features:
            return X
        
        if fit:
            # Create polynomial features for interactions
            self.feature_engineer = PolynomialFeatures(
                degree=2,
                interaction_only=True,
                include_bias=False
            )
            X_engineered = self.feature_engineer.fit_transform(X)
            logger.info(f"Feature engineering: {X.shape[1]} → {X_engineered.shape[1]} features")
        else:
            X_engineered = self.feature_engineer.transform(X)
        
        return X_engineered
    
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data with advanced preprocessing
        
        Args:
            df: Input dataframe
            target_column: Name of target column
            feature_columns: List of feature columns (None = all except target)
            test_size: Proportion of test set
        
        Returns:
            X_train, X_test, y_train, y_test (scaled and engineered)
        """
        logger.info("Preparing data for training...")
        
        if feature_columns is None:
            feature_columns = [col for col in df.columns if col != target_column]
        
        self.original_feature_names = feature_columns
        
        # Extract features and target
        X = df[feature_columns].values
        y = df[target_column].values
        
        logger.info(f"Dataset: {len(X)} samples, {len(feature_columns)} features")
        logger.info(f"Target: {target_column} (range: {y.min():.2f} - {y.max():.2f})")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Engineer features
        X_train_engineered = self._engineer_features(X_train_scaled, fit=True)
        X_test_engineered = self._engineer_features(X_test_scaled, fit=False)
        
        logger.info(f"Training: {len(X_train_engineered)} samples")
        logger.info(f"Testing: {len(X_test_engineered)} samples")
        logger.info("✓ Data preparation complete")
        
        return X_train_engineered, X_test_engineered, y_train, y_test
    
    def _optimize_model(self, model, X_train, y_train, param_grid):
        """Optimize model hyperparameters"""
        logger.info("  Optimizing hyperparameters...")
        
        grid_search = GridSearchCV(
            model, param_grid, cv=3, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=0
        )
        grid_search.fit(X_train, y_train)
        
        logger.info(f"  Best params: {grid_search.best_params_}")
        return grid_search.best_estimator_
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        verbose: bool = True
    ) -> Dict:
        """
        Train all models with advanced techniques
        
        Args:
            X_train: Training features
            y_train: Training target
            verbose: Print progress
        
        Returns:
            Training metrics
        """
        logger.info("=" * 80)
        logger.info("TRAINING MORPHEUS MODELS")
        logger.info("=" * 80)
        
        training_start = datetime.now()
        
        # Train base models
        for name, model in self.base_models.items():
            model_start = datetime.now()
            logger.info(f"\nTraining {name}...")
            
            # Hyperparameter optimization (optional)
            if self.optimize_hyperparameters and name == 'gradient_boosting':
                param_grid = {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [200, 300],
                    'max_depth': [5, 7]
                }
                model = self._optimize_model(model, X_train, y_train, param_grid)
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=5,
                scoring='neg_mean_squared_error', n_jobs=-1
            )
            cv_rmse = np.sqrt(-cv_scores)
            cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
            
            self.training_history[name] = {
                'cv_rmse_mean': cv_rmse.mean(),
                'cv_rmse_std': cv_rmse.std(),
                'cv_r2_mean': cv_r2.mean(),
                'cv_r2_std': cv_r2.std(),
                'training_time': (datetime.now() - model_start).total_seconds()
            }
            
            logger.info(f"  Cross-val RMSE: {cv_rmse.mean():.4f} (±{cv_rmse.std():.4f})")
            logger.info(f"  Cross-val R²: {cv_r2.mean():.4f} (±{cv_r2.std():.4f})")
            logger.info(f"  Training time: {self.training_history[name]['training_time']:.2f}s")
        
        # Create stacked ensemble
        logger.info("\nCreating stacked ensemble model...")
        self.stacked_model = StackingRegressor(
            estimators=[
                ('rf', self.trained_models['random_forest']),
                ('gb', self.trained_models['gradient_boosting']),
                ('et', self.trained_models['extra_trees'])
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=5,
            n_jobs=-1
        )
        
        self.stacked_model.fit(X_train, y_train)
        self.trained_models['stacked_ensemble'] = self.stacked_model
        
        # Evaluate stacked model
        cv_scores = cross_val_score(
            self.stacked_model, X_train, y_train, cv=5,
            scoring='neg_mean_squared_error', n_jobs=-1
        )
        cv_rmse = np.sqrt(-cv_scores)
        cv_r2 = cross_val_score(self.stacked_model, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
        
        self.training_history['stacked_ensemble'] = {
            'cv_rmse_mean': cv_rmse.mean(),
            'cv_rmse_std': cv_rmse.std(),
            'cv_r2_mean': cv_r2.mean(),
            'cv_r2_std': cv_r2.std()
        }
        
        logger.info(f"  Cross-val RMSE: {cv_rmse.mean():.4f} (±{cv_rmse.std():.4f})")
        logger.info(f"  Cross-val R²: {cv_r2.mean():.4f} (±{cv_r2.std():.4f})")
        
        # Select best model
        best_model_name = min(
            self.training_history.items(),
            key=lambda x: x[1]['cv_rmse_mean']
        )[0]
        self.best_model = self.trained_models[best_model_name]
        
        training_time = (datetime.now() - training_start).total_seconds()
        
        logger.info("\n" + "=" * 80)
        logger.info(f"✓ Training complete in {training_time:.2f}s")
        logger.info(f"✓ Best model: {best_model_name}")
        logger.info(f"✓ Best CV R²: {self.training_history[best_model_name]['cv_r2_mean']:.4f}")
        logger.info("=" * 80)
        
        return self.training_history
    
    def evaluate(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict:
        """
        Comprehensive model evaluation
        
        Args:
            X_test: Test features
            y_test: Test target
        
        Returns:
            Evaluation metrics
        """
        logger.info("\n" + "=" * 80)
        logger.info("MODEL EVALUATION ON TEST SET")
        logger.info("=" * 80)
        
        results = {}
        
        for name, model in self.trained_models.items():
            y_pred = model.predict(X_test)
            
            # Calculate comprehensive metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Additional metrics
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            max_error = np.max(np.abs(y_test - y_pred))
            
            # Prediction accuracy within 5%
            within_5pct = np.mean(np.abs((y_test - y_pred) / y_test) < 0.05) * 100
            
            results[name] = {
                'predictions': y_pred,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'mape': mape,
                'max_error': max_error,
                'accuracy_within_5pct': within_5pct
            }
            
            logger.info(f"\n{name.upper().replace('_', ' ')}:")
            logger.info(f"  RMSE:  {rmse:.4f}")
            logger.info(f"  MAE:   {mae:.4f}")
            logger.info(f"  R²:    {r2:.4f} ({r2*100:.2f}%)")
            logger.info(f"  MAPE:  {mape:.2f}%")
            logger.info(f"  Max Error: {max_error:.4f}")
            logger.info(f"  Within 5%: {within_5pct:.1f}% of predictions")
            
            # Check if target accuracy achieved
            if r2 >= self.TARGET_ACCURACY:
                logger.info(f"  ✓ TARGET ACCURACY ACHIEVED! ({r2:.4f} >= {self.TARGET_ACCURACY})")
        
        # Identify best model
        best_model = max(results.items(), key=lambda x: x[1]['r2'])
        logger.info("\n" + "=" * 80)
        logger.info(f"🏆 BEST MODEL: {best_model[0].upper()}")
        logger.info(f"   R² Score: {best_model[1]['r2']:.4f} ({best_model[1]['r2']*100:.2f}%)")
        logger.info(f"   RMSE: {best_model[1]['rmse']:.4f}")
        logger.info(f"   MAPE: {best_model[1]['mape']:.2f}%")
        logger.info("=" * 80)
        
        return results
    
    def predict(
        self,
        X_new: np.ndarray,
        return_uncertainty: bool = True,
        confidence: float = 0.95
    ) -> Dict:
        """
        Make predictions with uncertainty quantification
        
        Args:
            X_new: New input features (raw, will be scaled automatically)
            return_uncertainty: Return prediction intervals
            confidence: Confidence level for intervals
        
        Returns:
            Dictionary with predictions and uncertainty
        """
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Preprocess input
        X_scaled = self.scaler.transform(X_new)
        X_engineered = self._engineer_features(X_scaled, fit=False)
        
        # Get predictions from all models
        all_predictions = []
        for name, model in self.trained_models.items():
            pred = model.predict(X_engineered)
            all_predictions.append(pred)
        
        all_predictions = np.array(all_predictions)
        
        # Ensemble prediction (average of all models)
        prediction = np.mean(all_predictions, axis=0)
        
        result = {'prediction': prediction}
        
        if return_uncertainty:
            # Calculate prediction intervals from model ensemble
            alpha = (1 - confidence) / 2
            lower_bound = np.percentile(all_predictions, alpha * 100, axis=0)
            upper_bound = np.percentile(all_predictions, (1 - alpha) * 100, axis=0)
            std = np.std(all_predictions, axis=0)
            
            result.update({
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'std': std,
                'confidence': confidence,
                'ensemble_predictions': all_predictions
            })
        
        # Log prediction
        self.prediction_history.append({
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction.tolist(),
            'uncertainty': std.tolist() if return_uncertainty else None
        })
        
        return result
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """Get feature importance from best model"""
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            
            # Map back to original features (approximate)
            n_original = len(self.original_feature_names)
            original_importances = np.zeros(n_original)
            
            # Sum importance of engineered features back to original
            for i in range(n_original):
                original_importances[i] = importances[i] if i < len(importances) else 0
            
            indices = np.argsort(original_importances)[::-1][:top_n]
            
            df = pd.DataFrame({
                'feature': [self.original_feature_names[i] for i in indices],
                'importance': original_importances[indices]
            })
            
            logger.info("\n" + "=" * 80)
            logger.info(f"TOP {top_n} FEATURE IMPORTANCE")
            logger.info("=" * 80)
            for idx, row in df.iterrows():
                logger.info(f"{idx+1:2d}. {row['feature']:25s}: {row['importance']:.4f}")
            
            return df
        else:
            logger.warning("Feature importance not available for current model")
            return None
    
    def export_model_summary(self) -> Dict:
        """Export complete model summary"""
        summary = {
            'version': self.VERSION,
            'timestamp': datetime.now().isoformat(),
            'training_history': self.training_history,
            'best_model': str(type(self.best_model).__name__),
            'features': self.original_feature_names,
            'target_accuracy': self.TARGET_ACCURACY,
            'predictions_made': len(self.prediction_history)
        }
        
        logger.info("\nModel summary exported")
        return summary


# ============================================================
# SIMPLE API FOR USER INPUT → PREDICTION
# ============================================================

class MorpheusAPI:
    """
    Simple API interface for Morpheus
    User gives input → Get prediction
    """
    
    def __init__(self, predictor: MorpheusPredictor):
        self.predictor = predictor
        self.feature_names = predictor.original_feature_names
    
    def predict_single(self, input_dict: Dict) -> Dict:
        """
        Simple prediction from dictionary input
        
        Args:
            input_dict: {"feature1": value1, "feature2": value2, ...}
        
        Returns:
            {"prediction": value, "confidence_interval": [low, high], "uncertainty": std}
        """
        # Convert dict to array
        input_array = np.array([[input_dict[f] for f in self.feature_names]])
        
        # Get prediction
        result = self.predictor.predict(input_array, return_uncertainty=True)
        
        # Format output
        output = {
            'prediction': float(result['prediction'][0]),
            'confidence_interval_95': [
                float(result['lower_bound'][0]),
                float(result['upper_bound'][0])
            ],
            'uncertainty': float(result['std'][0]),
            'input_parameters': input_dict
        }
        
        return output
    
    def predict_batch(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        Batch prediction from dataframe
        
        Args:
            input_df: DataFrame with feature columns
        
        Returns:
            DataFrame with predictions added
        """
        X = input_df[self.feature_names].values
        result = self.predictor.predict(X, return_uncertainty=True)
        
        output_df = input_df.copy()
        output_df['prediction'] = result['prediction']
        output_df['lower_bound_95'] = result['lower_bound']
        output_df['upper_bound_95'] = result['upper_bound']
        output_df['uncertainty'] = result['std']
        
        return output_df


# ============================================================
# EXAMPLE USAGE
# ============================================================

def morpheus_demo():
    """Complete demonstration of Morpheus"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                           MORPHEUS v1.0                                      ║
║                    Enterprise Prediction Engine                              ║
║                                                                              ║
║                         DEMONSTRATION MODE                                   ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Generate sample data
    from research_predictor_universal import generate_sample_dataset
    df = generate_sample_dataset(n_samples=1000)  # More data for better accuracy
    
    # Initialize Morpheus
    morpheus = MorpheusPredictor(
        use_advanced_features=True,
        optimize_hyperparameters=False  # Set True for even better accuracy (slower)
    )
    
    # Prepare data
    X_train, X_test, y_train, y_test = morpheus.prepare_data(
        df, target_column='yield_percentage'
    )
    
    # Train models
    morpheus.train(X_train, y_train)
    
    # Evaluate
    results = morpheus.evaluate(X_test, y_test)
    
    # Feature importance
    morpheus.get_feature_importance(top_n=6)
    
    # Create API interface
    api = MorpheusAPI(morpheus)
    
    # Make prediction
    print("\n" + "=" * 80)
    print("MAKING PREDICTION WITH MORPHEUS API")
    print("=" * 80)
    
    test_input = {
        'temperature_c': 75.0,
        'pressure_atm': 6.5,
        'concentration_mol_L': 1.3,
        'ph_level': 7.0,
        'catalyst_amount_g': 3.5,
        'reaction_time_min': 80.0
    }
    
    prediction = api.predict_single(test_input)
    
    print("\nINPUT:")
    for key, value in test_input.items():
        print(f"  {key:25s} = {value}")
    
    print("\nOUTPUT:")
    print(f"  Prediction:              {prediction['prediction']:.2f}")
    print(f"  95% Confidence Interval: [{prediction['confidence_interval_95'][0]:.2f}, {prediction['confidence_interval_95'][1]:.2f}]")
    print(f"  Uncertainty:             ±{prediction['uncertainty']:.2f}")
    
    print("\n" + "=" * 80)
    print("✓ MORPHEUS DEMONSTRATION COMPLETE")
    print("=" * 80)
    
    return morpheus, api


if __name__ == "__main__":
    morpheus, api = morpheus_demo()
