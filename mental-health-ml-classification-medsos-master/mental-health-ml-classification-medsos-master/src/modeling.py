"""
Modeling Module for Happiness Index Prediction
Implements kNN Regressor, Linear Regression, and Random Forest Regressor
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

from config import (
    RANDOM_STATE, TEST_SIZE, MODELS_DIR,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN
)


def build_preprocessor(numerical_features, categorical_features):
    """
    Build preprocessing pipeline for numerical and categorical features
    
    Args:
        numerical_features: List of numerical feature names
        categorical_features: List of categorical feature names
        
    Returns:
        ColumnTransformer: Preprocessing pipeline
    """
    # Numerical features pipeline
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    # Categorical features pipeline
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )
    
    return preprocessor


def train_knn_regressor(X_train, y_train, X_test=None, y_test=None, use_grid_search=True):
    """
    Train k-Nearest Neighbors Regressor
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features (optional, for evaluation)
        y_test: Test target (optional, for evaluation)
        use_grid_search: Whether to use grid search for hyperparameter tuning
        
    Returns:
        dict: Model and results
    """
    print(f"\n{'='*60}")
    print("TRAINING K-NEAREST NEIGHBORS REGRESSOR")
    print(f"{'='*60}")
    
    # Build preprocessor
    numerical_features = [col for col in X_train.columns if X_train[col].dtype in [np.int64, np.float64]]
    categorical_features = [col for col in X_train.columns if X_train[col].dtype == 'object']
    
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # Create pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", KNeighborsRegressor())
    ])
    
    if use_grid_search:
        print("\n🔍 Performing Grid Search for hyperparameter tuning...")
        
        param_grid = {
            "regressor__n_neighbors": [3, 5, 7, 9, 11],
            "regressor__weights": ['uniform', 'distance'],
            "regressor__metric": ['euclidean', 'manhattan']
        }
        
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        
        print(f"\n✓ Best parameters: {grid_search.best_params_}")
        print(f"✓ Best CV score (RMSE): {-grid_search.best_score_:.4f}")
    else:
        print("\n🔧 Training with default parameters...")
        model = pipeline.fit(X_train, y_train)
    
    results = {
        'model': model,
        'model_name': 'K-Nearest Neighbors Regressor',
        'preprocessor': preprocessor
    }
    
    if X_test is not None and y_test is not None:
        from evaluation import evaluate_regression_model
        metrics = evaluate_regression_model(model, X_test, y_test, 'kNN Regressor')
        results['metrics'] = metrics
    
    return results


def train_linear_regression(X_train, y_train, X_test=None, y_test=None, use_regularization=False):
    """
    Train Linear Regression (or Ridge/Lasso if regularization is used)
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features (optional, for evaluation)
        y_test: Test target (optional, for evaluation)
        use_regularization: Whether to use Ridge/Lasso regularization
        
    Returns:
        dict: Model and results
    """
    print(f"\n{'='*60}")
    if use_regularization:
        print("TRAINING RIDGE REGRESSION")
    else:
        print("TRAINING LINEAR REGRESSION")
    print(f"{'='*60}")
    
    # Build preprocessor
    numerical_features = [col for col in X_train.columns if X_train[col].dtype in [np.int64, np.float64]]
    categorical_features = [col for col in X_train.columns if X_train[col].dtype == 'object']
    
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # Choose regressor
    if use_regularization:
        regressor = Ridge()
        model_name = 'Ridge Regression'
        
        print("\n🔍 Performing Grid Search for hyperparameter tuning...")
        param_grid = {
            "regressor__alpha": [0.01, 0.1, 1.0, 10.0]
        }
        
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ])
        
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        
        print(f"\n✓ Best parameters: {grid_search.best_params_}")
        print(f"✓ Best CV score (RMSE): {-grid_search.best_score_:.4f}")
    else:
        regressor = LinearRegression()
        model_name = 'Linear Regression'
        
        print("\n🔧 Training with default parameters...")
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ])
        model = pipeline.fit(X_train, y_train)
    
    results = {
        'model': model,
        'model_name': model_name,
        'preprocessor': preprocessor
    }
    
    if X_test is not None and y_test is not None:
        from evaluation import evaluate_regression_model
        metrics = evaluate_regression_model(model, X_test, y_test, model_name)
        results['metrics'] = metrics
    
    return results


def train_random_forest_regressor(X_train, y_train, X_test=None, y_test=None, use_grid_search=True):
    """
    Train Random Forest Regressor
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features (optional, for evaluation)
        y_test: Test target (optional, for evaluation)
        use_grid_search: Whether to use grid search for hyperparameter tuning
        
    Returns:
        dict: Model and results
    """
    print(f"\n{'='*60}")
    print("TRAINING RANDOM FOREST REGRESSOR")
    print(f"{'='*60}")
    
    # Build preprocessor
    numerical_features = [col for col in X_train.columns if X_train[col].dtype in [np.int64, np.float64]]
    categorical_features = [col for col in X_train.columns if X_train[col].dtype == 'object']
    
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # Create pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    ])
    
    if use_grid_search:
        print("\n🔍 Performing Grid Search for hyperparameter tuning...")
        
        param_grid = {
            "regressor__n_estimators": [50, 100, 200, 300],
            "regressor__max_depth": [5, 10, 15, 20, None],
            "regressor__min_samples_split": [2, 5, 10],
            "regressor__min_samples_leaf": [1, 2, 4],
            "regressor__max_features": ['sqrt', 'log2', None]
        }
        
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        
        print(f"\n✓ Best parameters: {grid_search.best_params_}")
        print(f"✓ Best CV score (RMSE): {-grid_search.best_score_:.4f}")
    else:
        print("\n🔧 Training with default parameters...")
        model = pipeline.fit(X_train, y_train)
    
    results = {
        'model': model,
        'model_name': 'Random Forest Regressor',
        'preprocessor': preprocessor
    }
    
    if X_test is not None and y_test is not None:
        from evaluation import evaluate_regression_model
        metrics = evaluate_regression_model(model, X_test, y_test, 'Random Forest Regressor')
        results['metrics'] = metrics
    
    return results


def train_all_models(X_train, y_train, X_test, y_test, 
                     use_grid_search=True, use_regularization=False):
    """
    Train all three regression models
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        use_grid_search: Whether to use grid search for hyperparameter tuning
        use_regularization: Whether to use regularization for Linear Regression
        
    Returns:
        dict: Dictionary containing all trained models and their results
    """
    print("\n" + "="*60)
    print("TRAINING ALL REGRESSION MODELS")
    print("="*60)
    
    models = {}
    
    # Train kNN Regressor
    models['knn'] = train_knn_regressor(
        X_train, y_train, X_test, y_test, 
        use_grid_search=use_grid_search
    )
    
    # Train Linear Regression
    models['linear'] = train_linear_regression(
        X_train, y_train, X_test, y_test,
        use_regularization=use_regularization
    )
    
    # Train Random Forest Regressor
    models['random_forest'] = train_random_forest_regressor(
        X_train, y_train, X_test, y_test,
        use_grid_search=use_grid_search
    )
    
    return models


def save_model(model_dict, model_key, save_dir=MODELS_DIR, suffix=""):
    """
    Save a trained model to disk
    
    Args:
        model_dict: Dictionary containing model and metadata
        model_key: Key identifier for the model
        save_dir: Directory to save the model
        suffix: Optional suffix to add to the filename (e.g., "_all_features")
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = model_dict['model_name'].lower().replace(' ', '_')
    suffix_str = f"_{suffix}" if suffix else ""
    filepath = save_dir / f"{model_key}_{model_name}{suffix_str}.joblib"
    
    joblib.dump(model_dict['model'], filepath)
    print(f"✓ Model saved to: {filepath}")
    
    return filepath


def load_model(filepath):
    """
    Load a trained model from disk
    
    Args:
        filepath: Path to the model file
        
    Returns:
        Trained model
    """
    return joblib.load(filepath)


def get_feature_importance(model_dict):
    """
    Get feature importance from Random Forest model
    
    Args:
        model_dict: Dictionary containing model and metadata
        
    Returns:
        pd.DataFrame: Feature importance dataframe or None
    """
    model = model_dict['model']
    model_name = model_dict['model_name']
    
    if 'Random Forest' in model_name:
        if hasattr(model.named_steps['regressor'], 'feature_importances_'):
            # Get feature names after preprocessing
            preprocessor = model.named_steps['preprocessor']
            
            # Get numerical feature names
            numerical_features = []
            categorical_features = []
            
            for name, transformer, features_in in preprocessor.transformers_:
                if name == 'num':
                    numerical_features = list(features_in)
                elif name == 'cat':
                    # Check if transformer is fitted
                    if hasattr(transformer, 'named_steps') and 'onehot' in transformer.named_steps:
                        onehot = transformer.named_steps['onehot']
                        # Check if onehot is fitted
                        if hasattr(onehot, 'get_feature_names_out'):
                            try:
                                cat_features = onehot.get_feature_names_out(features_in)
                                categorical_features = list(cat_features)
                            except:
                                # OneHotEncoder not fitted (no categorical features used)
                                categorical_features = []
            
            all_features = numerical_features + categorical_features
            importances = model.named_steps['regressor'].feature_importances_
            
            # Ensure lengths match
            if len(all_features) != len(importances):
                # Use generic names if mismatch
                all_features = [f"feature_{i}" for i in range(len(importances))]
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': all_features,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return importance_df
    
    return None


if __name__ == "__main__":
    # Example usage
    from data_preparation import prepare_data
    from feature_selection import perform_feature_selection
    
    # Load and prepare data
    df = prepare_data(use_kaggle=False, save_processed=False)
    
    # Prepare features and target
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    feature_cols = [col for col in feature_cols if col != TARGET_COLUMN]
    
    X = df[feature_cols]
    y = df[TARGET_COLUMN]
    
    # Perform feature selection
    feature_results = perform_feature_selection(X, y, plot_results=False)
    
    # Use selected features
    X_selected = X[feature_results['all_selected']]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Train all models
    models = train_all_models(
        X_train, y_train, X_test, y_test,
        use_grid_search=False,  # Set to True for full grid search (takes longer)
        use_regularization=False
    )
    
    print("\n✅ All models trained successfully!")

