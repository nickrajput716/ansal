import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             roc_curve, auc, precision_recall_curve, mean_squared_error, 
                             mean_absolute_error, r2_score)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class StudentPerformanceModel:
    def __init__(self, data_path='data/StudentsPerformance.csv'):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        
    def load_data(self):
        """Load and prepare the dataset"""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"\nDataset columns: {self.df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(self.df.head())
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n" + "="*80)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*80)
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print("\nCategorical Features Distribution:")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            print(f"\n{col}:")
            print(self.df[col].value_counts())
    
    def preprocess_data(self):
        """Preprocess data and create train/test split"""
        print("\n" + "="*80)
        print("DATA PREPROCESSING")
        print("="*80)
        
        # Create performance categories for classification (for evaluation)
        self.df['writing_category'] = pd.cut(self.df['writing score'], 
                                              bins=[0, 60, 80, 100], 
                                              labels=['Low', 'Medium', 'High'])
        
        # Features and target - use actual writing score for regression
        feature_cols = ['gender', 'race/ethnicity', 'parental level of education',
                       'lunch', 'test preparation course', 'math score', 'reading score']
        
        X = self.df[feature_cols]
        y = self.df['writing score']  # Use actual score, not category
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        print(f"\nTarget statistics in training set:")
        print(f"Mean: {self.y_train.mean():.2f}")
        print(f"Std: {self.y_train.std():.2f}")
        print(f"Min: {self.y_train.min():.2f}")
        print(f"Max: {self.y_train.max():.2f}")
        
        # Create preprocessor
        categorical_features = ['gender', 'race/ethnicity', 'parental level of education',
                               'lunch', 'test preparation course']
        numerical_features = ['math score', 'reading score']
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ])
        
        # Fit preprocessor
        self.X_train_processed = self.preprocessor.fit_transform(self.X_train)
        self.X_test_processed = self.preprocessor.transform(self.X_test)
        
        print(f"\nProcessed feature shape: {self.X_train_processed.shape}")
    
    def train_models(self):
        """Train multiple models and select the best one"""
        print("\n" + "="*80)
        print("MODEL TRAINING")
        print("="*80)
        
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression()
        }
        
        best_score = float('inf')
        best_model_name = None
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train_processed, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test_processed)
            
            # Calculate metrics
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            print(f"Mean Squared Error: {mse:.4f}")
            print(f"Root Mean Squared Error: {rmse:.4f}")
            print(f"Mean Absolute Error: {mae:.4f}")
            print(f"R² Score: {r2:.4f}")
            
            if rmse < best_score:
                best_score = rmse
                best_model_name = name
                self.model = model
        
        print(f"\n{'='*80}")
        print(f"Best Model: {best_model_name} with RMSE: {best_score:.4f}")
        print(f"{'='*80}")
    
    def evaluate_model(self):
        """Evaluate the model and generate metrics"""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        # Predictions
        y_pred = self.model.predict(self.X_test_processed)
        
        # Regression metrics
        mse = mean_squared_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)
        
        print(f"\nRegression Metrics:")
        print(f"Mean Squared Error: {mse:.4f}")
        print(f"Root Mean Squared Error: {rmse:.4f}")
        print(f"Mean Absolute Error: {mae:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        # Create categories for classification metrics
        y_test_cat = pd.cut(self.y_test, bins=[0, 60, 80, 100], labels=['Low', 'Medium', 'High'])
        y_pred_cat = pd.cut(y_pred, bins=[0, 60, 80, 100], labels=['Low', 'Medium', 'High'])
        
        # Accuracy on categories
        accuracy = accuracy_score(y_test_cat, y_pred_cat)
        print(f"\nCategorical Accuracy: {accuracy:.4f}")
        
        # Classification Report
        print("\nClassification Report (by category):")
        print(classification_report(y_test_cat, y_pred_cat))
        
        # Confusion Matrix
        self.plot_confusion_matrix(y_test_cat, y_pred_cat)
        
        # Prediction vs Actual scatter plot
        self.plot_prediction_scatter(self.y_test, y_pred)
        
        # Residuals plot
        self.plot_residuals(self.y_test, y_pred)
        
        # Feature Importance
        if hasattr(self.model, 'feature_importances_'):
            self.plot_feature_importance()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Low', 'Medium', 'High'],
                    yticklabels=['Low', 'Medium', 'High'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("\n✓ Confusion matrix saved to outputs/confusion_matrix.png")
    
    def plot_prediction_scatter(self, y_true, y_pred):
        """Plot predicted vs actual scores"""
        plt.figure(figsize=(10, 8))
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidths=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Writing Score', fontsize=12)
        plt.ylabel('Predicted Writing Score', fontsize=12)
        plt.title('Predicted vs Actual Writing Scores', fontsize=16, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('outputs/prediction_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Prediction scatter plot saved to outputs/prediction_scatter.png")
    
    def plot_residuals(self, y_true, y_pred):
        """Plot residuals"""
        residuals = y_true - y_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Residuals vs Predicted
        ax1.scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidths=0.5)
        ax1.axhline(y=0, color='r', linestyle='--', lw=2)
        ax1.set_xlabel('Predicted Values', fontsize=12)
        ax1.set_ylabel('Residuals', fontsize=12)
        ax1.set_title('Residual Plot', fontsize=14, fontweight='bold')
        ax1.grid(alpha=0.3)
        
        # Residuals histogram
        ax2.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Residuals', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Residuals Distribution', fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/residuals.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Residuals plot saved to outputs/residuals.png")
    
    def plot_feature_importance(self):
        """Plot feature importance"""
        importances = self.model.feature_importances_
        
        # Get feature names
        cat_features = self.preprocessor.named_transformers_['cat'].get_feature_names_out(
            ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
        )
        feature_names = ['math score', 'reading score'] + list(cat_features)
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        plt.figure(figsize=(12, 8))
        plt.bar(range(len(indices)), importances[indices], color='steelblue', alpha=0.8)
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title('Top 15 Feature Importances', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Feature importance plot saved to outputs/feature_importance.png")
    
    def save_model(self):
        """Save the trained model and preprocessor"""
        print("\n" + "="*80)
        print("SAVING MODEL")
        print("="*80)
        
        with open('models/student_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        
        with open('models/preprocessor.pkl', 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        print("✓ Model saved to models/student_model.pkl")
        print("✓ Preprocessor saved to models/preprocessor.pkl")
    
    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        print("\n" + "="*80)
        print("STUDENT PERFORMANCE PREDICTION - ML PIPELINE")
        print("="*80)
        
        self.load_data()
        self.explore_data()
        self.preprocess_data()
        self.train_models()
        self.evaluate_model()
        self.save_model()
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nGenerated Files:")
        print("  - models/student_model.pkl")
        print("  - models/preprocessor.pkl")
        print("  - outputs/confusion_matrix.png")
        print("  - outputs/prediction_scatter.png")
        print("  - outputs/residuals.png")
        print("  - outputs/feature_importance.png")

if __name__ == '__main__':
    # Create necessary directories
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Run the pipeline
    model = StudentPerformanceModel()
    model.run_complete_pipeline()