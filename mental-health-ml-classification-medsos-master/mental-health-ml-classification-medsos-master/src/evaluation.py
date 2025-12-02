"""
Evaluation Module for Happiness Index Prediction
Implements regression metrics: RMSE, MAE, R², MAPE
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.model_selection import cross_val_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import FIGURES_DIR


def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE)
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        float: MAPE value
    """
    # Avoid division by zero
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_regression_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a regression model using multiple metrics
    
    Args:
        model: Trained regression model
        X_test: Test features
        y_test: True target values
        model_name: Name of the model for reporting
        
    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = calculate_mape(y_test, y_pred)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape,
        'model_name': model_name
    }
    
    # Print results
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS: {model_name}")
    print(f"{'='*60}")
    print(f"RMSE:  {rmse:.4f}")
    print(f"MAE:   {mae:.4f}")
    print(f"R²:    {r2:.4f}")
    print(f"MAPE:  {mape:.4f}%")
    
    return metrics


def compare_models(models_dict, save_path=None):
    """
    Compare multiple models and create comparison table/visualization
    
    Args:
        models_dict: Dictionary of model results (from modeling.py)
        save_path: Path to save comparison plot
    """
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")
    
    # Extract metrics
    comparison_data = []
    for key, model_dict in models_dict.items():
        if 'metrics' in model_dict:
            metrics = model_dict['metrics']
            comparison_data.append({
                'Model': metrics['model_name'],
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'R²': metrics['R2'],
                'MAPE': metrics['MAPE']
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\n📊 Comparison Table:")
    print(comparison_df.to_string(index=False))
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # RMSE comparison
    sns.barplot(data=comparison_df, x='Model', y='RMSE', ax=axes[0, 0], palette='viridis')
    axes[0, 0].set_title('RMSE Comparison (Lower is Better)', fontweight='bold')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # MAE comparison
    sns.barplot(data=comparison_df, x='Model', y='MAE', ax=axes[0, 1], palette='viridis')
    axes[0, 1].set_title('MAE Comparison (Lower is Better)', fontweight='bold')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # R² comparison
    sns.barplot(data=comparison_df, x='Model', y='R²', ax=axes[1, 0], palette='viridis')
    axes[1, 0].set_title('R² Score Comparison (Higher is Better)', fontweight='bold')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # MAPE comparison
    sns.barplot(data=comparison_df, x='Model', y='MAPE', ax=axes[1, 1], palette='viridis')
    axes[1, 1].set_title('MAPE Comparison (Lower is Better)', fontweight='bold')
    axes[1, 1].set_ylabel('MAPE (%)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Comparison plot saved to: {save_path}")
    
    plt.show()
    
    return comparison_df


def plot_actual_vs_predicted(models_dict, X_test, y_test, save_dir=FIGURES_DIR, filename="actual_vs_predicted.png"):
    """
    Plot actual vs predicted values for all models
    
    Args:
        models_dict: Dictionary of model results
        X_test: Test features
        y_test: True target values
        save_dir: Directory to save plots
        filename: Name of the file to save (default: "actual_vs_predicted.png")
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (key, model_dict) in enumerate(models_dict.items()):
        model = model_dict['model']
        model_name = model_dict['model_name']
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Create scatter plot
        axes[idx].scatter(y_test, y_pred, alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[idx].plot([min_val, max_val], [min_val, max_val], 
                      'r--', linewidth=2, label='Perfect Prediction')
        
        # Calculate R² for annotation
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        axes[idx].set_xlabel('Actual Happiness Index', fontsize=11)
        axes[idx].set_ylabel('Predicted Happiness Index', fontsize=11)
        axes[idx].set_title(f'{model_name}\nR² = {r2:.4f}, RMSE = {rmse:.4f}', 
                           fontweight='bold', fontsize=12)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = save_dir / filename
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Actual vs Predicted plots saved to: {save_path}")
    
    plt.show()


def plot_residuals(models_dict, X_test, y_test, save_dir=FIGURES_DIR, filename="residual_plots.png"):
    """
    Plot residual plots for all models
    
    Args:
        models_dict: Dictionary of model results
        X_test: Test features
        y_test: True target values
        save_dir: Directory to save plots
        filename: Name of the file to save (default: "residual_plots.png")
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (key, model_dict) in enumerate(models_dict.items()):
        model = model_dict['model']
        model_name = model_dict['model_name']
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate residuals
        residuals = y_test - y_pred
        
        # Create residual plot
        axes[idx].scatter(y_pred, residuals, alpha=0.5, s=20)
        axes[idx].axhline(y=0, color='r', linestyle='--', linewidth=2)
        
        axes[idx].set_xlabel('Predicted Happiness Index', fontsize=11)
        axes[idx].set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
        axes[idx].set_title(f'Residual Plot: {model_name}', fontweight='bold', fontsize=12)
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = save_dir / filename
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Residual plots saved to: {save_path}")
    
    plt.show()


def plot_feature_importance(model_dict, top_n=10, save_path=None):
    """
    Plot feature importance from Random Forest model
    
    Args:
        model_dict: Dictionary containing model and metadata
        top_n: Number of top features to show
        save_path: Path to save the plot
    """
    from modeling import get_feature_importance
    
    importance_df = get_feature_importance(model_dict)
    
    if importance_df is None:
        print("⚠ Feature importance not available for this model type")
        return None
    
    # Plot top features
    top_features = importance_df.head(top_n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
    plt.title(f'Top {top_n} Feature Importance - {model_dict["model_name"]}', 
              fontweight='bold', fontsize=14)
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Feature importance plot saved to: {save_path}")
    
    plt.show()
    
    return importance_df


def cross_validate_model(model, X, y, cv=5, scoring='neg_root_mean_squared_error'):
    """
    Perform cross-validation on a model
    
    Args:
        model: Trained model
        X: Features
        y: Target
        cv: Number of folds
        scoring: Scoring metric
        
    Returns:
        dict: Cross-validation results
    """
    print(f"\n{'='*60}")
    print(f"CROSS-VALIDATION: {model['model_name']}")
    print(f"{'='*60}")
    
    cv_scores = cross_val_score(
        model['model'], X, y, 
        cv=cv, 
        scoring=scoring,
        n_jobs=-1
    )
    
    # Convert to positive RMSE (since scoring is negative)
    if 'rmse' in scoring.lower() or 'root_mean_squared_error' in scoring.lower():
        cv_scores = -cv_scores
    
    mean_score = cv_scores.mean()
    std_score = cv_scores.std()
    
    print(f"\nCV Scores: {cv_scores}")
    print(f"Mean: {mean_score:.4f}")
    print(f"Std:  {std_score:.4f}")
    print(f"95% CI: [{mean_score - 1.96*std_score:.4f}, {mean_score + 1.96*std_score:.4f}]")
    
    return {
        'scores': cv_scores,
        'mean': mean_score,
        'std': std_score,
        'cv': cv
    }


def generate_evaluation_report(models_dict, X_test, y_test, save_path=None):
    """
    Generate comprehensive evaluation report
    
    Args:
        models_dict: Dictionary of model results
        X_test: Test features
        y_test: True target values
        save_path: Path to save the report
    """
    report_lines = []
    report_lines.append("="*60)
    report_lines.append("HAPPINESS INDEX PREDICTION - EVALUATION REPORT")
    report_lines.append("="*60)
    report_lines.append("")
    
    # Model comparison
    comparison_df = compare_models(models_dict, save_path=None)
    
    report_lines.append("MODEL COMPARISON")
    report_lines.append("-"*60)
    report_lines.append(comparison_df.to_string(index=False))
    report_lines.append("")
    
    # Best model
    best_model_idx = comparison_df['RMSE'].idxmin()
    best_model = comparison_df.loc[best_model_idx, 'Model']
    
    report_lines.append("BEST MODEL")
    report_lines.append("-"*60)
    report_lines.append(f"Model: {best_model}")
    report_lines.append(f"RMSE:  {comparison_df.loc[best_model_idx, 'RMSE']:.4f}")
    report_lines.append(f"MAE:   {comparison_df.loc[best_model_idx, 'MAE']:.4f}")
    report_lines.append(f"R²:    {comparison_df.loc[best_model_idx, 'R²']:.4f}")
    report_lines.append(f"MAPE:  {comparison_df.loc[best_model_idx, 'MAPE']:.4f}%")
    report_lines.append("")
    
    # Detailed metrics for each model
    report_lines.append("DETAILED METRICS")
    report_lines.append("-"*60)
    for key, model_dict in models_dict.items():
        if 'metrics' in model_dict:
            metrics = model_dict['metrics']
            report_lines.append(f"\n{metrics['model_name']}:")
            report_lines.append(f"  RMSE: {metrics['RMSE']:.4f}")
            report_lines.append(f"  MAE:  {metrics['MAE']:.4f}")
            report_lines.append(f"  R²:   {metrics['R2']:.4f}")
            report_lines.append(f"  MAPE: {metrics['MAPE']:.4f}%")
    
    report_text = "\n".join(report_lines)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
        print(f"\n✓ Evaluation report saved to: {save_path}")
    
    print("\n" + report_text)
    
    return report_text


if __name__ == "__main__":
    # Example usage
    from data_preparation import prepare_data
    from feature_selection import perform_feature_selection
    from modeling import train_all_models
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN
    
    # Load data
    df = prepare_data(use_kaggle=False, save_processed=False)
    
    # Prepare features
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    feature_cols = [col for col in feature_cols if col != TARGET_COLUMN]
    
    X = df[feature_cols]
    y = df[TARGET_COLUMN]
    
    # Feature selection
    feature_results = perform_feature_selection(X, y, plot_results=False)
    X_selected = X[feature_results['all_selected']]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Train models
    models = train_all_models(
        X_train, y_train, X_test, y_test,
        use_grid_search=False
    )
    
    # Evaluate
    comparison_df = compare_models(models, save_path=FIGURES_DIR / "model_comparison.png")
    plot_actual_vs_predicted(models, X_test, y_test)
    plot_residuals(models, X_test, y_test)
    
    # Generate report
    generate_evaluation_report(
        models, X_test, y_test,
        save_path="reports/evaluation_report.txt"
    )
    
    print("\n✅ Evaluation completed!")

