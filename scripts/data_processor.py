"""
Data Processing Utilities for Marketing Campaign Analysis

This module provides utility functions for data preprocessing, feature engineering,
and data validation for the marketing campaign analytics project.

Author: Jefferson Jimenez Monge
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class MarketingDataProcessor:
    """
    A comprehensive data processor for marketing campaign data.
    
    This class handles data loading, preprocessing, feature engineering,
    and data validation for marketing campaign analytics.
    """
    
    def __init__(self, data_path=None):
        """
        Initialize the data processor.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the dataset file
        """
        self.data_path = data_path
        self.df = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.target_column = 'Response'
        
    def load_data(self, data_path=None):
        """
        Load data from CSV file.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the dataset file
            
        Returns:
        --------
        pd.DataFrame
            Loaded dataset
        """
        if data_path:
            self.data_path = data_path
            
        if not self.data_path:
            raise ValueError("No data path provided")
            
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"Data loaded successfully. Shape: {self.df.shape}")
            return self.df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def basic_info(self):
        """
        Display basic information about the dataset.
        """
        if self.df is None:
            print("No data loaded. Please load data first.")
            return
            
        print("="*60)
        print("DATASET BASIC INFORMATION")
        print("="*60)
        print(f"Shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        print(f"Data types:\n{self.df.dtypes}")
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        print(f"\nBasic statistics:\n{self.df.describe()}")
    
    def preprocess_data(self):
        """
        Perform comprehensive data preprocessing.
        
        Returns:
        --------
        pd.DataFrame
            Preprocessed dataset
        """
        if self.df is None:
            print("No data loaded. Please load data first.")
            return None
            
        df_processed = self.df.copy()
        
        # Convert date column
        if 'Dt_Customer' in df_processed.columns:
            df_processed['Dt_Customer'] = pd.to_datetime(df_processed['Dt_Customer'])
        
        # Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Create engineered features
        df_processed = self._create_features(df_processed)
        
        # Encode categorical variables
        df_processed = self._encode_categorical(df_processed)
        
        print("Data preprocessing completed successfully.")
        return df_processed
    
    def _handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with handled missing values
        """
        # Fill missing income with median
        if 'Income' in df.columns:
            df['Income'] = df['Income'].fillna(df['Income'].median())
        
        # Fill any remaining missing values with appropriate defaults
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
        
        return df
    
    def _create_features(self, df):
        """
        Create engineered features for better model performance.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with engineered features
        """
        # Customer lifetime
        if 'Dt_Customer' in df.columns:
            df['Customer_Lifetime_Days'] = (df['Dt_Customer'].max() - df['Dt_Customer']).dt.days
        
        # Total spending
        spending_columns = ['MntWines', 'MntFruits', 'MntMeatProducts', 
                           'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
        if all(col in df.columns for col in spending_columns):
            df['Total_Spent'] = df[spending_columns].sum(axis=1)
        
        # Total purchases
        purchase_columns = ['NumDealsPurchases', 'NumWebPurchases', 
                           'NumCatalogPurchases', 'NumStorePurchases']
        if all(col in df.columns for col in purchase_columns):
            df['Total_Purchases'] = df[purchase_columns].sum(axis=1)
        
        # Total children
        if 'Kidhome' in df.columns and 'Teenhome' in df.columns:
            df['Total_Children'] = df['Kidhome'] + df['Teenhome']
        
        # Total campaigns accepted
        campaign_columns = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 
                           'AcceptedCmp4', 'AcceptedCmp5']
        if all(col in df.columns for col in campaign_columns):
            df['Total_Campaigns_Accepted'] = df[campaign_columns].sum(axis=1)
        
        # Age groups
        if 'Age' in df.columns:
            df['Age_Group'] = pd.cut(df['Age'], 
                                   bins=[0, 30, 45, 60, 100], 
                                   labels=['Young', 'Middle-aged', 'Senior', 'Elderly'])
        
        # Income groups
        if 'Income' in df.columns:
            df['Income_Group'] = pd.cut(df['Income'], 
                                      bins=[0, 30000, 60000, 100000, float('inf')], 
                                      labels=['Low', 'Medium', 'High', 'Very High'])
        
        # Spending categories
        if 'Total_Spent' in df.columns:
            df['Spending_Category'] = pd.cut(df['Total_Spent'], 
                                           bins=[0, 200, 500, 1000, float('inf')], 
                                           labels=['Low', 'Medium', 'High', 'Very High'])
        
        # Purchase frequency (purchases per month)
        if 'Total_Purchases' in df.columns and 'Customer_Lifetime_Days' in df.columns:
            df['Purchase_Frequency'] = df['Total_Purchases'] / (df['Customer_Lifetime_Days'] / 30)
            df['Purchase_Frequency'] = df['Purchase_Frequency'].fillna(0)
        
        # Average spending per purchase
        if 'Total_Spent' in df.columns and 'Total_Purchases' in df.columns:
            df['Avg_Spending_per_Purchase'] = df['Total_Spent'] / (df['Total_Purchases'] + 1)
        
        return df
    
    def _encode_categorical(self, df):
        """
        Encode categorical variables.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with encoded categorical variables
        """
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_columns:
            if col not in ['Dt_Customer']:  # Skip date columns
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        return df
    
    def prepare_modeling_data(self, test_size=0.2, random_state=42):
        """
        Prepare data for machine learning modeling.
        
        Parameters:
        -----------
        test_size : float
            Proportion of data to use for testing
        random_state : int
            Random state for reproducibility
            
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        if self.df is None:
            print("No data loaded. Please load data first.")
            return None, None, None, None
        
        # Preprocess data
        df_processed = self.preprocess_data()
        
        # Select features for modeling
        feature_columns = [col for col in df_processed.columns 
                          if col not in ['ID', 'Dt_Customer', self.target_column]]
        
        # Handle any remaining missing values
        df_processed = df_processed.dropna()
        
        X = df_processed[feature_columns]
        y = df_processed[self.target_column]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.feature_columns = feature_columns
        
        print(f"Training set shape: {X_train_scaled.shape}")
        print(f"Test set shape: {X_test_scaled.shape}")
        print(f"Target distribution in training set: {np.bincount(y_train)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_feature_importance_dataframe(self, feature_importance, top_n=20):
        """
        Create a dataframe with feature importance scores.
        
        Parameters:
        -----------
        feature_importance : array-like
            Feature importance scores
        top_n : int
            Number of top features to return
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with feature importance
        """
        if not self.feature_columns:
            print("No feature columns available. Please prepare modeling data first.")
            return None
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df
    
    def save_processed_data(self, output_path):
        """
        Save processed data to CSV file.
        
        Parameters:
        -----------
        output_path : str
            Path to save the processed data
        """
        if self.df is None:
            print("No data loaded. Please load data first.")
            return
        
        df_processed = self.preprocess_data()
        df_processed.to_csv(output_path, index=False)
        print(f"Processed data saved to: {output_path}")


def main():
    """
    Example usage of the MarketingDataProcessor class.
    """
    # Initialize processor
    processor = MarketingDataProcessor()
    
    # Load data
    df = processor.load_data('../data/processed_marketing_campaign.csv')
    
    if df is not None:
        # Display basic info
        processor.basic_info()
        
        # Prepare modeling data
        X_train, X_test, y_train, y_test = processor.prepare_modeling_data()
        
        if X_train is not None:
            print("Data preparation completed successfully!")
            print(f"Features: {len(processor.feature_columns)}")
            print(f"Training samples: {X_train.shape[0]}")
            print(f"Test samples: {X_test.shape[0]}")


if __name__ == "__main__":
    main()
