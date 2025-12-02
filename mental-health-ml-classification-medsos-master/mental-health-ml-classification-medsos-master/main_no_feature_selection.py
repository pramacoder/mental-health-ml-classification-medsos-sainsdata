"""
Main Pipeline Orchestrator for Happiness Index Prediction (Without Feature Selection)
Runs the complete pipeline: Data Preparation -> Modeling -> Evaluation
Uses ALL features without feature selection
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    TEST_SIZE, RANDOM_STATE, NUMERICAL_FEATURES, 
    CATEGORICAL_FEATURES, TARGET_COLUMN, PROCESSED_DATA_PATH
)
from data_preparation import prepare_data
from modeling import train_all_models, save_model
from evaluation import (
    compare_models, plot_actual_vs_predicted, plot_residuals,
    plot_feature_importance, generate_evaluation_report
)


def main(use_kaggle=False, use_grid_search=False, use_regularization=False):
    """
    Main pipeline function (without feature selection)
    
    Args:
        use_kaggle: Whether to download datasets from Kaggle
        use_grid_search: Whether to use grid search for hyperparameter tuning
        use_regularization: Whether to use regularization for Linear Regression
    """
    print("\n" + "="*70)
    print("HAPPINESS INDEX PREDICTION - PIPELINE WITHOUT FEATURE SELECTION")
    print("="*70)
    
    # ============================================================
    # PHASE 1: DATA PREPARATION
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 1: DATA PREPARATION")
    print("="*70)
    
    # Check if processed data exists
    if PROCESSED_DATA_PATH.exists():
        print(f"\n[OK] Found processed dataset at: {PROCESSED_DATA_PATH}")
        print("  Loading processed dataset...")
        df = pd.read_csv(PROCESSED_DATA_PATH)
        print(f"  [OK] Dataset loaded: {df.shape}")
    else:
        print("\n[WARNING] Processed dataset not found. Running data preparation...")
        df = prepare_data(use_kaggle=use_kaggle, save_processed=True)
    
    # ============================================================
    # PHASE 2: FEATURE PREPARATION (NO FEATURE SELECTION)
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 2: FEATURE PREPARATION (USING ALL FEATURES)")
    print("="*70)
    
    # Prepare features and target - use ALL features
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    feature_cols = [col for col in feature_cols if col != TARGET_COLUMN]
    
    # Filter to only columns that exist in the dataset
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols]
    y = df[TARGET_COLUMN]
    
    print(f"\n[INFO] Using ALL features: {len(feature_cols)}")
    print(f"  {feature_cols}")
    print(f"[INFO] Target: {TARGET_COLUMN}")
    print(f"[INFO] Dataset shape: {X.shape}")
    print(f"[INFO] No feature selection performed - using all available features")
    
    # ============================================================
    # PHASE 3: DATA SPLITTING
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 3: DATA SPLITTING")
    print("="*70)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    
    print(f"\n[OK] Training set: {X_train.shape[0]} samples")
    print(f"[OK] Test set: {X_test.shape[0]} samples")
    print(f"[OK] Number of features: {X_train.shape[1]}")
    
    # ============================================================
    # PHASE 4: MODELING
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 4: MODELING (WITH ALL FEATURES)")
    print("="*70)
    
    models = train_all_models(
        X_train, y_train, X_test, y_test,
        use_grid_search=use_grid_search,
        use_regularization=use_regularization
    )
    
    # ============================================================
    # PHASE 5: EVALUATION & COMPARISON
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 5: EVALUATION & COMPARISON")
    print("="*70)
    
    # Model comparison
    comparison_df = compare_models(
        models,
        save_path="reports/figures/model_comparison_all_features.png"
    )
    
    # Actual vs Predicted plots
    plot_actual_vs_predicted(
        models, X_test, y_test,
        save_dir="reports/figures",
        filename="actual_vs_predicted_all_features.png"
    )
    
    # Residual plots
    plot_residuals(
        models, X_test, y_test,
        save_dir="reports/figures",
        filename="residual_plots_all_features.png"
    )
    
    # Feature importance (for Random Forest)
    if 'random_forest' in models:
        plot_feature_importance(
            models['random_forest'],
            top_n=10,
            save_path="reports/figures/feature_importance_all_features.png"
        )
    
    # Generate comprehensive report
    generate_evaluation_report(
        models, X_test, y_test,
        save_path="reports/evaluation_report_all_features.txt"
    )
    
    # Save models for Streamlit app
    print("\n" + "="*70)
    print("SAVING MODELS FOR STREAMLIT APP (WITH ALL FEATURES)")
    print("="*70)
    
    for key, model_dict in models.items():
        try:
            save_model(model_dict, key, save_dir="models", suffix="all_features")
        except Exception as e:
            print(f"Warning: Could not save {key} model: {str(e)}")
    
    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n[INFO] Best Model:")
    best_model_idx = comparison_df['RMSE'].idxmin()
    best_model = comparison_df.loc[best_model_idx, 'Model']
    print(f"  Model: {best_model}")
    print(f"  RMSE:  {comparison_df.loc[best_model_idx, 'RMSE']:.4f}")
    print(f"  MAE:   {comparison_df.loc[best_model_idx, 'MAE']:.4f}")
    print(f"  R²:    {comparison_df.loc[best_model_idx, 'R²']:.4f}")
    print(f"  MAPE:  {comparison_df.loc[best_model_idx, 'MAPE']:.4f}%")
    
    print("\n[INFO] Outputs saved to:")
    print("  - Models: models/ (with '_all_features' suffix)")
    print("  - Reports: reports/")
    print("  - Figures: reports/figures/")
    
    print("\n[INFO] Note: Models trained with ALL features (no feature selection)")
    
    return models, comparison_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Happiness Index Prediction Pipeline (Without Feature Selection)"
    )
    parser.add_argument(
        "--use-kaggle",
        action="store_true",
        help="Download datasets from Kaggle (requires kagglehub setup)"
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Use grid search for hyperparameter tuning (slower but better)"
    )
    parser.add_argument(
        "--regularization",
        action="store_true",
        help="Use Ridge regression instead of Linear Regression"
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    models, comparison_df = main(
        use_kaggle=args.use_kaggle,
        use_grid_search=args.grid_search,
        use_regularization=args.regularization
    )
    
    print("\n✅ All done!")

