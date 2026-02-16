"""
Research Experiment Predictive Model System - Universal Version
===============================================================
Works in any Python environment (Jupyter, Colab, local machine)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import os
warnings.filterwarnings('ignore')

class ExperimentPredictor:
    """
    Comprehensive predictive model for research experiments
    """
    
    def __init__(self):
        self.models = {
            'random_forest': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=200, random_state=42),
            'neural_network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=1000)
        }
        self.scaler = StandardScaler()
        self.feature_names = None
        self.trained_models = {}
        self.training_history = {}
        
    def prepare_data(self, df, target_column, feature_columns=None):
        """
        Prepare data for training with proper scaling and splitting
        """
        if feature_columns is None:
            feature_columns = [col for col in df.columns if col != target_column]
        
        self.feature_names = feature_columns
        X = df[feature_columns].values
        y = df[target_column].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self, X_train, y_train):
        """
        Train all models and store performance metrics
        """
        print("Training predictive models...")
        print("=" * 60)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Cross-validation scores
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                       scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores)
            
            self.training_history[name] = {
                'cv_rmse_mean': cv_rmse.mean(),
                'cv_rmse_std': cv_rmse.std()
            }
            
            print(f"  Cross-validation RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std():.4f})")
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models and return comprehensive metrics
        """
        results = {}
        
        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)
        
        for name, model in self.trained_models.items():
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Calculate percentage errors
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            results[name] = {
                'predictions': y_pred,
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'mape': mape
            }
            
            print(f"\n{name.upper().replace('_', ' ')}:")
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE:  {mae:.4f}")
            print(f"  R²:   {r2:.4f}")
            print(f"  MAPE: {mape:.2f}%")
        
        return results
    
    def predict_with_uncertainty(self, X_new, model_name='random_forest', confidence=0.95):
        """
        Make predictions with uncertainty quantification using prediction intervals
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        X_new_scaled = self.scaler.transform(X_new)
        
        # Get prediction
        prediction = model.predict(X_new_scaled)
        
        # Calculate percentiles for confidence interval
        alpha = (1 - confidence) / 2
        
        # Calculate prediction intervals using bootstrapping for ensemble methods
        if hasattr(model, 'estimators_'):
            # For ensemble methods, use predictions from individual estimators
            estimator_predictions = np.array([
                estimator.predict(X_new_scaled) 
                for estimator in model.estimators_
            ])
            
            lower_bound = np.percentile(estimator_predictions, alpha * 100, axis=0)
            upper_bound = np.percentile(estimator_predictions, (1 - alpha) * 100, axis=0)
            prediction_std = np.std(estimator_predictions, axis=0)
        else:
            # For other models, use a simple heuristic based on training error
            cv_rmse = self.training_history.get(model_name, {}).get('cv_rmse_mean', 1.0)
            prediction_std = np.full(prediction.shape, cv_rmse)
            z_score = stats.norm.ppf(1 - alpha)
            lower_bound = prediction - z_score * prediction_std
            upper_bound = prediction + z_score * prediction_std
        
        return {
            'prediction': prediction,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'std': prediction_std,
            'confidence': confidence
        }
    
    def calculate_expected_accuracy(self, X_new, y_true=None, model_name='random_forest'):
        """
        Calculate expected accuracy metrics for new predictions
        """
        model = self.trained_models[model_name]
        X_new_scaled = self.scaler.transform(X_new)
        
        predictions = model.predict(X_new_scaled)
        
        # Get cross-validation error as expected error
        expected_rmse = self.training_history[model_name]['cv_rmse_mean']
        expected_rmse_std = self.training_history[model_name]['cv_rmse_std']
        
        result = {
            'predictions': predictions,
            'expected_rmse': expected_rmse,
            'expected_rmse_range': (
                expected_rmse - expected_rmse_std,
                expected_rmse + expected_rmse_std
            ),
            'confidence_score': 1 - (expected_rmse_std / expected_rmse)
        }
        
        if y_true is not None:
            actual_rmse = np.sqrt(mean_squared_error(y_true, predictions))
            result['actual_rmse'] = actual_rmse
            result['prediction_quality'] = 'Excellent' if actual_rmse < expected_rmse else 'As Expected'
        
        return result
    
    def feature_importance_analysis(self, model_name='random_forest'):
        """
        Analyze which features are most important for predictions
        """
        model = self.trained_models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print(f"\n{'=' * 60}")
            print(f"FEATURE IMPORTANCE ANALYSIS ({model_name})")
            print('=' * 60)
            
            for i, idx in enumerate(indices):
                print(f"{i+1}. {self.feature_names[idx]:20s}: {importances[idx]:.4f}")
            
            return pd.DataFrame({
                'feature': [self.feature_names[i] for i in indices],
                'importance': importances[indices]
            })
        else:
            print(f"Feature importance not available for {model_name}")
            return None
    
    def sensitivity_analysis(self, X_base, feature_idx, variation_range=0.2, n_points=20):
        """
        Perform sensitivity analysis: how predictions change with one feature
        """
        model = self.trained_models['random_forest']
        X_base_scaled = self.scaler.transform(X_base)
        
        # Get base prediction
        base_pred = model.predict(X_base_scaled)[0]
        
        # Create variations of the feature
        feature_values = np.linspace(
            X_base[0, feature_idx] * (1 - variation_range),
            X_base[0, feature_idx] * (1 + variation_range),
            n_points
        )
        
        predictions = []
        for val in feature_values:
            X_varied = X_base.copy()
            X_varied[0, feature_idx] = val
            X_varied_scaled = self.scaler.transform(X_varied)
            pred = model.predict(X_varied_scaled)[0]
            predictions.append(pred)
        
        return {
            'feature_name': self.feature_names[feature_idx],
            'feature_values': feature_values,
            'predictions': np.array(predictions),
            'base_value': X_base[0, feature_idx],
            'base_prediction': base_pred
        }
    
    def scenario_analysis(self, X_base, scenarios):
        """
        Compare multiple what-if scenarios
        """
        results = []
        
        for scenario_name, modifications in scenarios.items():
            X_scenario = X_base.copy()
            
            # Apply modifications
            for feature_name, new_value in modifications.items():
                feature_idx = self.feature_names.index(feature_name)
                X_scenario[0, feature_idx] = new_value
            
            # Get prediction with uncertainty
            pred_result = self.predict_with_uncertainty(X_scenario)
            
            results.append({
                'scenario': scenario_name,
                'prediction': pred_result['prediction'][0],
                'lower_bound': pred_result['lower_bound'][0],
                'upper_bound': pred_result['upper_bound'][0],
                'uncertainty': pred_result['std'][0]
            })
        
        return pd.DataFrame(results)
    
    def visualize_results(self, X_test, y_test, save_path='prediction_analysis.png'):
        """
        Create comprehensive visualization of model performance
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Research Experiment Prediction Analysis', fontsize=16, fontweight='bold')
        
        # 1. Prediction vs Actual for best model
        model = self.trained_models['random_forest']
        y_pred = model.predict(X_test)
        
        axes[0, 0].scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidths=0.5)
        axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                       'r--', lw=2, label='Perfect Prediction')
        axes[0, 0].set_xlabel('Actual Values', fontsize=11)
        axes[0, 0].set_ylabel('Predicted Values', fontsize=11)
        axes[0, 0].set_title('Prediction Accuracy', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residual plot
        residuals = y_test - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidths=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0, 1].set_xlabel('Predicted Values', fontsize=11)
        axes[0, 1].set_ylabel('Residuals', fontsize=11)
        axes[0, 1].set_title('Residual Analysis', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Model comparison
        model_names = list(self.trained_models.keys())
        rmse_scores = [np.sqrt(mean_squared_error(y_test, self.trained_models[name].predict(X_test))) 
                      for name in model_names]
        
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        axes[0, 2].bar(range(len(model_names)), rmse_scores, color=colors, alpha=0.8, edgecolor='black')
        axes[0, 2].set_xticks(range(len(model_names)))
        axes[0, 2].set_xticklabels([n.replace('_', '\n') for n in model_names], fontsize=9)
        axes[0, 2].set_ylabel('RMSE', fontsize=11)
        axes[0, 2].set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
        axes[0, 2].grid(True, alpha=0.3, axis='y')
        
        # 4. Feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]  # Top 10
            
            axes[1, 0].barh(range(len(indices)), importances[indices], color='#9b59b6', alpha=0.8)
            axes[1, 0].set_yticks(range(len(indices)))
            axes[1, 0].set_yticklabels([self.feature_names[i] for i in indices], fontsize=9)
            axes[1, 0].set_xlabel('Importance Score', fontsize=11)
            axes[1, 0].set_title('Top 10 Feature Importance', fontsize=12, fontweight='bold')
            axes[1, 0].invert_yaxis()
            axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # 5. Error distribution
        axes[1, 1].hist(residuals, bins=30, color='#e67e22', alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1, 1].set_xlabel('Prediction Error', fontsize=11)
        axes[1, 1].set_ylabel('Frequency', fontsize=11)
        axes[1, 1].set_title('Error Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # 6. Prediction intervals for sample points
        sample_indices = np.random.choice(len(X_test), min(30, len(X_test)), replace=False)
        X_sample = X_test[sample_indices]
        y_sample = y_test[sample_indices]
        
        pred_results = self.predict_with_uncertainty(X_sample)
        
        x_pos = np.arange(len(sample_indices))
        axes[1, 2].errorbar(x_pos, pred_results['prediction'], 
                           yerr=[pred_results['prediction'] - pred_results['lower_bound'],
                                pred_results['upper_bound'] - pred_results['prediction']],
                           fmt='o', color='#3498db', ecolor='lightgray', 
                           elinewidth=2, capsize=3, label='Predictions with 95% CI')
        axes[1, 2].scatter(x_pos, y_sample, color='red', marker='x', s=50, 
                          label='Actual Values', zorder=5)
        axes[1, 2].set_xlabel('Sample Index', fontsize=11)
        axes[1, 2].set_ylabel('Value', fontsize=11)
        axes[1, 2].set_title('Prediction Uncertainty', fontsize=12, fontweight='bold')
        axes[1, 2].legend(fontsize=9)
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nVisualization saved to: {save_path}")
        plt.show()
        return fig


def generate_sample_dataset(n_samples=500):
    """
    Generate a sample research dataset
    Simulates a chemical reaction experiment with multiple parameters
    """
    np.random.seed(42)
    
    # Experimental parameters
    temperature = np.random.uniform(20, 100, n_samples)  # Celsius
    pressure = np.random.uniform(1, 10, n_samples)  # atm
    concentration = np.random.uniform(0.1, 2.0, n_samples)  # mol/L
    ph_level = np.random.uniform(4, 10, n_samples)
    catalyst_amount = np.random.uniform(0, 5, n_samples)  # grams
    reaction_time = np.random.uniform(10, 120, n_samples)  # minutes
    
    # Complex relationship to simulate real experimental outcome (yield %)
    yield_percentage = (
        30 +  # Base yield
        0.3 * temperature +  # Temperature effect
        2.5 * pressure +  # Pressure effect
        8 * concentration +  # Concentration effect
        -1.5 * np.abs(ph_level - 7) +  # Optimal pH around 7
        3 * catalyst_amount +  # Catalyst effect
        0.05 * reaction_time +  # Time effect
        0.01 * temperature * pressure +  # Interaction effect
        -0.05 * temperature**2 / 100 +  # Non-linear temperature
        np.random.normal(0, 3, n_samples)  # Experimental noise
    )
    
    # Clip yield to realistic range
    yield_percentage = np.clip(yield_percentage, 10, 95)
    
    # Create DataFrame
    df = pd.DataFrame({
        'temperature_c': temperature,
        'pressure_atm': pressure,
        'concentration_mol_L': concentration,
        'ph_level': ph_level,
        'catalyst_amount_g': catalyst_amount,
        'reaction_time_min': reaction_time,
        'yield_percentage': yield_percentage
    })
    
    return df


# ============================================================
# SIMPLE USAGE EXAMPLE
# ============================================================

def simple_example():
    """
    Simplified example that works anywhere
    """
    print("=" * 60)
    print("RESEARCH EXPERIMENT PREDICTOR - SIMPLE EXAMPLE")
    print("=" * 60)
    
    # Generate sample data
    print("\n1. Generating sample dataset...")
    df = generate_sample_dataset(n_samples=500)
    print(f"   Created {len(df)} experiments")
    
    # Initialize and train
    print("\n2. Training models...")
    predictor = ExperimentPredictor()
    X_train, X_test, y_train, y_test = predictor.prepare_data(df, 'yield_percentage')
    predictor.train_models(X_train, y_train)
    
    # Evaluate
    print("\n3. Evaluating performance...")
    results = predictor.evaluate_models(X_test, y_test)
    
    # Make prediction
    print("\n4. Making prediction for new experiment...")
    new_experiment = np.array([[60, 5.0, 1.0, 7.0, 2.5, 60]])
    
    prediction = predictor.predict_with_uncertainty(new_experiment)
    
    print(f"\n{'='*60}")
    print(f"PREDICTION RESULT:")
    print(f"{'='*60}")
    print(f"Predicted Yield: {prediction['prediction'][0]:.2f}%")
    print(f"95% CI: [{prediction['lower_bound'][0]:.2f}%, {prediction['upper_bound'][0]:.2f}%]")
    print(f"Uncertainty: ±{prediction['std'][0]:.2f}%")
    
    # Feature importance
    print(f"\n5. Feature importance...")
    importance_df = predictor.feature_importance_analysis()
    
    # Visualize
    print(f"\n6. Creating visualizations...")
    predictor.visualize_results(X_test, y_test)
    
    print(f"\n{'='*60}")
    print("DONE! Check the visualization above.")
    print(f"{'='*60}")
    
    return predictor, df


if __name__ == "__main__":
    predictor, df = simple_example()
