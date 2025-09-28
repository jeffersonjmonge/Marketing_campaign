"""
Model Evaluation Utilities for Marketing Campaign Analysis

This module provides comprehensive model evaluation functions including
performance metrics, visualization, and model comparison capabilities.

Author: Jefferson Jimenez Monge
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, precision_recall_curve, average_precision_score,
                           accuracy_score, precision_score, recall_score, f1_score)
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    A comprehensive model evaluator for marketing campaign prediction models.
    
    This class provides methods for evaluating model performance, creating
    visualizations, and comparing multiple models.
    """
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.results = {}
        self.models = {}
        
    def evaluate_model(self, model, X_test, y_test, model_name="Model", 
                      y_pred=None, y_pred_proba=None):
        """
        Evaluate a single model and store results.
        
        Parameters:
        -----------
        model : sklearn model
            Trained model to evaluate
        X_test : array-like
            Test features
        y_test : array-like
            True test labels
        model_name : str
            Name of the model
        y_pred : array-like, optional
            Predicted labels (if not provided, will be generated)
        y_pred_proba : array-like, optional
            Predicted probabilities (if not provided, will be generated)
            
        Returns:
        --------
        dict
            Dictionary containing evaluation metrics
        """
        # Generate predictions if not provided
        if y_pred is None:
            y_pred = model.predict(X_test)
        
        if y_pred_proba is None:
            try:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            except:
                y_pred_proba = None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        }
        
        # Store results
        self.results[model_name] = {
            'metrics': metrics,
            'y_true': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'model': model
        }
        
        self.models[model_name] = model
        
        print(f"\n{model_name} Evaluation Results:")
        print("="*50)
        for metric, value in metrics.items():
            if value is not None:
                print(f"{metric.capitalize()}: {value:.4f}")
        
        return metrics
    
    def plot_confusion_matrix(self, model_name, figsize=(8, 6)):
        """
        Plot confusion matrix for a specific model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        figsize : tuple
            Figure size
        """
        if model_name not in self.results:
            print(f"Model {model_name} not found in results.")
            return
        
        y_true = self.results[model_name]['y_true']
        y_pred = self.results[model_name]['y_pred']
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Response', 'Response'],
                   yticklabels=['No Response', 'Response'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curves(self, figsize=(10, 8)):
        """
        Plot ROC curves for all evaluated models.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        plt.figure(figsize=figsize)
        
        for model_name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(result['y_true'], result['y_pred_proba'])
                auc_score = result['metrics']['roc_auc']
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_precision_recall_curves(self, figsize=(10, 8)):
        """
        Plot precision-recall curves for all evaluated models.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        plt.figure(figsize=figsize)
        
        for model_name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                precision, recall, _ = precision_recall_curve(result['y_true'], result['y_pred_proba'])
                avg_precision = average_precision_score(result['y_true'], result['y_pred_proba'])
                
                plt.plot(recall, precision, label=f'{model_name} (AP = {avg_precision:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_metrics_comparison(self, figsize=(12, 8)):
        """
        Plot comparison of metrics across all models.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        """
        # Prepare data for plotting
        metrics_data = []
        for model_name, result in self.results.items():
            for metric, value in result['metrics'].items():
                if value is not None:
                    metrics_data.append({
                        'Model': model_name,
                        'Metric': metric.replace('_', ' ').title(),
                        'Value': value
                    })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Create subplots
        metrics = metrics_df['Metric'].unique()
        n_metrics = len(metrics)
        n_cols = 2
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, metric in enumerate(metrics):
            row = i // n_cols
            col = i % n_cols
            
            metric_data = metrics_df[metrics_df['Metric'] == metric]
            
            axes[row, col].bar(metric_data['Model'], metric_data['Value'])
            axes[row, col].set_title(f'{metric}')
            axes[row, col].set_ylabel('Score')
            axes[row, col].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(metric_data['Value']):
                axes[row, col].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Hide empty subplots
        for i in range(n_metrics, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def create_model_comparison_table(self):
        """
        Create a comprehensive comparison table of all models.
        
        Returns:
        --------
        pd.DataFrame
            Comparison table
        """
        comparison_data = []
        
        for model_name, result in self.results.items():
            row = {'Model': model_name}
            row.update(result['metrics'])
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False, na_last=True)
        
        return comparison_df
    
    def plot_feature_importance(self, model_name, feature_names, top_n=20, figsize=(10, 8)):
        """
        Plot feature importance for tree-based models.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        feature_names : list
            List of feature names
        top_n : int
            Number of top features to display
        figsize : tuple
            Figure size
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found.")
            return
        
        model = self.models[model_name]
        
        # Check if model has feature_importances_ attribute
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            print(f"Model {model_name} does not support feature importance.")
            return
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=True).tail(top_n)
        
        # Plot
        plt.figure(figsize=figsize)
        plt.barh(importance_df['feature'], importance_df['importance'])
        plt.xlabel('Feature Importance')
        plt.title(f'Feature Importance - {model_name}')
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def generate_classification_report(self, model_name):
        """
        Generate detailed classification report for a model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
            
        Returns:
        --------
        str
            Classification report
        """
        if model_name not in self.results:
            print(f"Model {model_name} not found in results.")
            return None
        
        y_true = self.results[model_name]['y_true']
        y_pred = self.results[model_name]['y_pred']
        
        report = classification_report(y_true, y_pred, 
                                     target_names=['No Response', 'Response'])
        
        print(f"\nClassification Report - {model_name}")
        print("="*50)
        print(report)
        
        return report
    
    def plot_prediction_distribution(self, model_name, figsize=(12, 5)):
        """
        Plot distribution of predicted probabilities.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        figsize : tuple
            Figure size
        """
        if model_name not in self.results:
            print(f"Model {model_name} not found in results.")
            return
        
        y_true = self.results[model_name]['y_true']
        y_pred_proba = self.results[model_name]['y_pred_proba']
        
        if y_pred_proba is None:
            print(f"Model {model_name} does not have probability predictions.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Distribution by true class
        for class_label in [0, 1]:
            mask = y_true == class_label
            ax1.hist(y_pred_proba[mask], alpha=0.7, 
                    label=f'True Class {class_label}', bins=30)
        
        ax1.set_xlabel('Predicted Probability')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'Prediction Distribution - {model_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot by true class
        data_for_box = [y_pred_proba[y_true == 0], y_pred_proba[y_true == 1]]
        ax2.boxplot(data_for_box, labels=['No Response', 'Response'])
        ax2.set_ylabel('Predicted Probability')
        ax2.set_title(f'Prediction Distribution by Class - {model_name}')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename):
        """
        Save evaluation results to CSV file.
        
        Parameters:
        -----------
        filename : str
            Output filename
        """
        comparison_df = self.create_model_comparison_table()
        comparison_df.to_csv(filename, index=False)
        print(f"Results saved to {filename}")


def main():
    """
    Example usage of the ModelEvaluator class.
    """
    evaluator = ModelEvaluator()
    print("ModelEvaluator initialized successfully!")
    print("Use this class to evaluate and compare machine learning models.")


if __name__ == "__main__":
    main()
