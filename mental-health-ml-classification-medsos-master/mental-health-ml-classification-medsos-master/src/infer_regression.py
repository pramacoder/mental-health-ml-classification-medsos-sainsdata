"""
Inference Module for Happiness Index Prediction (Regression)
"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Union
import warnings
warnings.filterwarnings('ignore')

from config import MODELS_DIR, NUMERICAL_FEATURES, CATEGORICAL_FEATURES


class HappinessIndexPredictor:
    """
    Happiness Index Prediction System (Regression)
    
    This class provides methods to load trained regression models and make predictions
    on new data for Happiness Index (continuous value 0-10).
    """
    
    def __init__(self, model_key='knn', use_all_features=False):
        """
        Initialize the predictor
        
        Args:
            model_key: Key identifier for the model ('knn', 'linear', 'random_forest')
            use_all_features: If True, load model with '_all_features' suffix (without feature selection)
        """
        self.model_key = model_key
        self.use_all_features = use_all_features
        self.model = None
        self.model_name = None
        
    def load_model(self, model_key=None, use_all_features=None):
        """
        Load the trained regression model
        
        Args:
            model_key: Key identifier for the model ('knn', 'linear', 'random_forest')
            use_all_features: If True, load model with '_all_features' suffix (without feature selection)
        """
        if model_key:
            self.model_key = model_key
        if use_all_features is not None:
            self.use_all_features = use_all_features
        
        # Determine model suffix
        suffix = "_all_features" if self.use_all_features else ""
        
        # Try to find model file with specific suffix first
        model_files = list(MODELS_DIR.glob(f"{self.model_key}_*{suffix}.joblib"))
        
        if not model_files:
            # Try alternative naming patterns
            if suffix:
                # Try with suffix in different positions
                model_files = list(MODELS_DIR.glob(f"*{self.model_key}*{suffix}.joblib"))
            else:
                # Try without suffix
                model_files = list(MODELS_DIR.glob(f"*{self.model_key}*.joblib"))
                # Filter out models with _all_features suffix
                model_files = [f for f in model_files if "_all_features" not in f.stem]
        
        if not model_files:
            raise FileNotFoundError(
                f"Model not found for key '{self.model_key}' with use_all_features={self.use_all_features}. "
                f"Available models in {MODELS_DIR}: {list(MODELS_DIR.glob('*.joblib'))}"
            )
        
        # Load the first matching model
        model_path = model_files[0]
        self.model = joblib.load(model_path)
        
        # Extract model name from filename
        self.model_name = model_path.stem.replace(f"{self.model_key}_", "").replace("_all_features", "").replace("_", " ").title()
        if self.use_all_features:
            self.model_name += " (All Features)"
        
        print(f"Model loaded successfully: {self.model_name}")
        print(f"Model path: {model_path}")
        print(f"Using all features: {self.use_all_features}")
    
    def predict_single(self,
                      age: float,
                      daily_screen_time: float,
                      sleep_quality: float,
                      stress_level: float,
                      days_without_social_media: float = 2.0,
                      exercise_frequency: float = 3.0,
                      gender: str = "Male",
                      social_media_platform: str = "Facebook") -> Dict[str, Union[float, Dict]]:
        """
        Make prediction for a single instance
        
        Args:
            age: Age of the person
            daily_screen_time: Hours spent on screen per day
            sleep_quality: Sleep quality score (1-10)
            stress_level: Stress level score (1-10)
            days_without_social_media: Days without social media
            exercise_frequency: Exercise frequency per week
            gender: Gender (Male/Female/Other)
            social_media_platform: Social media platform used
            
        Returns:
            Dictionary containing prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Create input data
        input_data = {
            'Age': age,
            'Daily_Screen_Time(hrs)': daily_screen_time,
            'Sleep_Quality(1-10)': sleep_quality,
            'Stress_Level(1-10)': stress_level,
            'Days_Without_Social_Media': days_without_social_media,
            'Exercise_Frequency(week)': exercise_frequency,
            'Gender': gender,
            'Social_Media_Platform': social_media_platform
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Select only the required features (exclude target)
        feature_cols = [col for col in NUMERICAL_FEATURES + CATEGORICAL_FEATURES 
                       if col != 'Happiness_Index(1-10)']
        
        # Filter to only columns that exist in the dataframe
        available_cols = [col for col in feature_cols if col in df.columns]
        X = df[available_cols]
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        
        # Clip to valid range (0-10)
        prediction = np.clip(prediction, 0, 10)
        
        return {
            'predicted_happiness_index': float(prediction),
            'input_data': input_data,
            'model_name': self.model_name
        }
    
    def predict_batch(self, data: List[Dict]) -> List[Dict]:
        """
        Make predictions for multiple instances
        
        Args:
            data: List of dictionaries containing input data
            
        Returns:
            List of prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        results = []
        
        for item in data:
            try:
                result = self.predict_single(**item)
                results.append(result)
            except Exception as e:
                results.append({
                    'error': str(e),
                    'input_data': item
                })
        
        return results
    
    def predict_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions from a pandas DataFrame
        
        Args:
            df: DataFrame containing input features
            
        Returns:
            DataFrame with predictions added
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Select only the required features
        feature_cols = [col for col in NUMERICAL_FEATURES + CATEGORICAL_FEATURES 
                       if col != 'Happiness_Index(1-10)']
        available_cols = [col for col in feature_cols if col in df.columns]
        X = df[available_cols]
        
        # Make predictions
        predictions = self.model.predict(X)
        
        # Clip to valid range
        predictions = np.clip(predictions, 0, 10)
        
        # Add predictions to DataFrame
        result_df = df.copy()
        result_df['predicted_happiness_index'] = predictions
        
        return result_df
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        info = {
            'model_type': type(self.model.named_steps['regressor']).__name__,
            'model_name': self.model_name,
            'model_key': self.model_key,
            'features': NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        }
        
        # Add model-specific parameters if available
        if hasattr(self.model.named_steps['regressor'], 'get_params'):
            info['model_params'] = self.model.named_steps['regressor'].get_params()
        
        return info


if __name__ == "__main__":
    # Example usage
    print("Happiness Index Prediction System - Inference")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = HappinessIndexPredictor(model_key='knn')
        predictor.load_model()
        
        # Example prediction
        print("\nExample prediction:")
        result = predictor.predict_single(
            age=25,
            daily_screen_time=5.0,
            sleep_quality=7.0,
            stress_level=6.0,
            days_without_social_media=2.0,
            exercise_frequency=3.0,
            gender="Male",
            social_media_platform="Facebook"
        )
        
        print(f"Predicted Happiness Index: {result['predicted_happiness_index']:.2f}")
        print(f"Model: {result['model_name']}")
        
        # Get model info
        print("\nModel Information:")
        info = predictor.get_model_info()
        for key, value in info.items():
            if key != 'model_params':
                print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"Error: {str(e)}")


