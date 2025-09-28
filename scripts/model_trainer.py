"""
Advanced Model Training Script for Marketing Campaign Analytics

This script implements comprehensive machine learning model training with
hyperparameter optimization, cross-validation, and model comparison.

Author: Jefferson Jimenez Monge
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imbalanced_learn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import optuna
import joblib
import warnings
warnings.filterwarnings('ignore')

from data_processor import MarketingDataProcessor
from model_evaluator import ModelEvaluator


class AdvancedModelTrainer:
    """
    Advanced model trainer with hyperparameter optimization and comprehensive evaluation.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the model trainer.
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.evaluator = ModelEvaluator()
        self.scaler = StandardScaler()
        
    def prepare_data(self, data_path):
        """
        Prepare data for training.
        
        Parameters:
        -----------
        data_path : str
            Path to the dataset
            
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        # Load and preprocess data
        processor = MarketingDataProcessor(data_path)
        df = processor.load_data()
        
        if df is None:
            raise ValueError("Failed to load data")
        
        # Prepare modeling data
        X_train, X_test, y_train, y_test = processor.prepare_modeling_data(
            test_size=0.2, random_state=self.random_state
        )
        
        # Apply SMOTE to handle class imbalance
        smote = SMOTE(random_state=self.random_state)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        print(f"Original training set: {X_train.shape}")
        print(f"Balanced training set: {X_train_balanced.shape}")
        print(f"Class distribution after SMOTE: {np.bincount(y_train_balanced)}")
        
        return X_train_balanced, X_test, y_train_balanced, y_test
    
    def optimize_xgboost(self, X_train, y_train, n_trials=100):
        """
        Optimize XGBoost hyperparameters using Optuna.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        n_trials : int
            Number of optimization trials
            
        Returns:
        --------
        dict
            Best parameters
        """
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'random_state': self.random_state
            }
            
            model = xgb.XGBClassifier(**params)
            cv_scores = cross_val_score(model, X_train, y_train, 
                                      cv=StratifiedKFold(n_splits=5, shuffle=True, 
                                                       random_state=self.random_state),
                                      scoring='roc_auc')
            return cv_scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        self.best_params['XGBoost'] = study.best_params
        return study.best_params
    
    def optimize_lightgbm(self, X_train, y_train, n_trials=100):
        """
        Optimize LightGBM hyperparameters using Optuna.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        n_trials : int
            Number of optimization trials
            
        Returns:
        --------
        dict
            Best parameters
        """
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'random_state': self.random_state
            }
            
            model = lgb.LGBMClassifier(**params)
            cv_scores = cross_val_score(model, X_train, y_train, 
                                      cv=StratifiedKFold(n_splits=5, shuffle=True, 
                                                       random_state=self.random_state),
                                      scoring='roc_auc')
            return cv_scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        self.best_params['LightGBM'] = study.best_params
        return study.best_params
    
    def train_models(self, X_train, y_train, optimize_hyperparams=True):
        """
        Train multiple models with optional hyperparameter optimization.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        optimize_hyperparams : bool
            Whether to optimize hyperparameters
        """
        print("Training models...")
        
        # Logistic Regression (baseline)
        print("Training Logistic Regression...")
        lr_model = LogisticRegression(random_state=self.random_state, max_iter=1000)
        lr_model.fit(X_train, y_train)
        self.models['Logistic Regression'] = lr_model
        
        # Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        self.models['Random Forest'] = rf_model
        
        # Gradient Boosting
        print("Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=self.random_state
        )
        gb_model.fit(X_train, y_train)
        self.models['Gradient Boosting'] = gb_model
        
        # XGBoost
        print("Training XGBoost...")
        if optimize_hyperparams:
            print("Optimizing XGBoost hyperparameters...")
            xgb_params = self.optimize_xgboost(X_train, y_train, n_trials=50)
            xgb_model = xgb.XGBClassifier(**xgb_params)
        else:
            xgb_model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state
            )
        xgb_model.fit(X_train, y_train)
        self.models['XGBoost'] = xgb_model
        
        # LightGBM
        print("Training LightGBM...")
        if optimize_hyperparams:
            print("Optimizing LightGBM hyperparameters...")
            lgb_params = self.optimize_lightgbm(X_train, y_train, n_trials=50)
            lgb_model = lgb.LGBMClassifier(**lgb_params)
        else:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state
            )
        lgb_model.fit(X_train, y_train)
        self.models['LightGBM'] = lgb_model
        
        print("Model training completed!")
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models.
        
        Parameters:
        -----------
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        """
        print("Evaluating models...")
        
        for name, model in self.models.items():
            print(f"\nEvaluating {name}...")
            self.evaluator.evaluate_model(model, X_test, y_test, name)
        
        # Generate comparison plots
        print("\nGenerating evaluation plots...")
        self.evaluator.plot_roc_curves()
        self.evaluator.plot_precision_recall_curves()
        self.evaluator.plot_metrics_comparison()
        
        # Create comparison table
        comparison_df = self.evaluator.create_model_comparison_table()
        print("\nModel Comparison Results:")
        print(comparison_df)
        
        return comparison_df
    
    def get_best_model(self):
        """
        Get the best performing model based on ROC-AUC score.
        
        Returns:
        --------
        tuple
            (model_name, model_object)
        """
        best_model_name = None
        best_auc = 0
        
        for name, result in self.evaluator.results.items():
            auc = result['metrics']['roc_auc']
            if auc and auc > best_auc:
                best_auc = auc
                best_model_name = name
        
        if best_model_name:
            return best_model_name, self.models[best_model_name]
        else:
            return None, None
    
    def save_models(self, output_dir='models'):
        """
        Save trained models to disk.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save models
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for name, model in self.models.items():
            filename = f"{output_dir}/{name.lower().replace(' ', '_')}_model.pkl"
            joblib.dump(model, filename)
            print(f"Saved {name} to {filename}")
        
        # Save best parameters
        if self.best_params:
            joblib.dump(self.best_params, f"{output_dir}/best_parameters.pkl")
            print(f"Saved best parameters to {output_dir}/best_parameters.pkl")
    
    def load_models(self, model_dir='models'):
        """
        Load trained models from disk.
        
        Parameters:
        -----------
        model_dir : str
            Directory containing models
        """
        import os
        import glob
        
        model_files = glob.glob(f"{model_dir}/*_model.pkl")
        
        for file_path in model_files:
            model_name = os.path.basename(file_path).replace('_model.pkl', '').replace('_', ' ').title()
            model = joblib.load(file_path)
            self.models[model_name] = model
            print(f"Loaded {model_name} from {file_path}")
        
        # Load best parameters if available
        params_file = f"{model_dir}/best_parameters.pkl"
        if os.path.exists(params_file):
            self.best_params = joblib.load(params_file)
            print(f"Loaded best parameters from {params_file}")


def main():
    """
    Main function to run the complete model training pipeline.
    """
    print("="*60)
    print("MARKETING CAMPAIGN MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Initialize trainer
    trainer = AdvancedModelTrainer(random_state=42)
    
    # Prepare data
    print("\n1. Preparing data...")
    try:
        X_train, X_test, y_train, y_test = trainer.prepare_data('../data/processed_marketing_campaign.csv')
    except Exception as e:
        print(f"Error preparing data: {e}")
        return
    
    # Train models
    print("\n2. Training models...")
    trainer.train_models(X_train, y_train, optimize_hyperparams=True)
    
    # Evaluate models
    print("\n3. Evaluating models...")
    comparison_df = trainer.evaluate_models(X_test, y_test)
    
    # Get best model
    best_name, best_model = trainer.get_best_model()
    if best_name:
        print(f"\n4. Best performing model: {best_name}")
        print(f"   ROC-AUC Score: {trainer.evaluator.results[best_name]['metrics']['roc_auc']:.4f}")
    
    # Save models
    print("\n5. Saving models...")
    trainer.save_models()
    
    # Save results
    comparison_df.to_csv('model_comparison_results.csv', index=False)
    print("Model comparison results saved to model_comparison_results.csv")
    
    print("\n" + "="*60)
    print("MODEL TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()
