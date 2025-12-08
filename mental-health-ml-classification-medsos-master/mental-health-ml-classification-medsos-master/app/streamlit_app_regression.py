"""
Streamlit Web Application for Happiness Index Prediction (Regression)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add src to path for imports
src_path = str(Path(__file__).parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Import modules
try:
    from infer_regression import HappinessIndexPredictor
    from config import MODELS_DIR
except ImportError as e:
    st.error(f"Import error: {e}")
    st.stop()


# Page configuration
st.set_page_config(
    page_title="Happiness Index Prediction System",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 2rem;
        border-radius: 1rem;
        border: 3px solid #1f77b4;
        text-align: center;
        margin: 1rem 0;
    }
    .happiness-score {
        font-size: 4rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = 'knn'
if 'use_all_features' not in st.session_state:
    st.session_state.use_all_features = False


def load_model(model_key='knn', use_all_features=False):
    """Load the trained regression model and return predictor instance"""
    try:
        # Reload module to ensure we have the latest version
        import importlib
        if 'infer_regression' in sys.modules:
            importlib.reload(sys.modules['infer_regression'])
            # Re-import after reload
            from infer_regression import HappinessIndexPredictor
        else:
            from infer_regression import HappinessIndexPredictor
        
        # Create predictor instance with all features parameter
        predictor = HappinessIndexPredictor(model_key=model_key, use_all_features=use_all_features)
        predictor.load_model()
        return predictor
    except TypeError as e:
        # If TypeError about unexpected keyword argument, try without it
        if 'unexpected keyword argument' in str(e) and 'use_all_features' in str(e):
            st.warning("Using fallback: model version may not support use_all_features parameter")
            try:
                predictor = HappinessIndexPredictor(model_key=model_key)
                if hasattr(predictor, 'use_all_features'):
                    predictor.use_all_features = use_all_features
                predictor.load_model()
                return predictor
            except Exception as e2:
                st.error(f"Error loading model (fallback): {str(e2)}")
                return None
        else:
            st.error(f"Error loading model: {str(e)}")
            import traceback
            st.error(f"Traceback: {traceback.format_exc()}")
            return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        import traceback
        st.error(f"Traceback: {traceback.format_exc()}")
        return None


def get_available_models(use_all_features=False):
    """Get list of available trained models"""
    model_files = list(MODELS_DIR.glob("*.joblib"))
    models = []
    
    suffix = "_all_features" if use_all_features else ""
    
    for model_file in model_files:
        name = model_file.stem
        
        # Filter based on use_all_features
        if use_all_features and "_all_features" not in name:
            continue
        if not use_all_features and "_all_features" in name:
            continue
        
        if 'knn' in name.lower():
            models.append(('knn', 'K-Nearest Neighbors'))
        elif 'linear' in name.lower() or 'regression' in name.lower():
            models.append(('linear', 'Linear Regression'))
        elif 'random' in name.lower() or 'forest' in name.lower():
            models.append(('random_forest', 'Random Forest'))
    
    # Remove duplicates
    models = list(dict(models).items())
    
    if not models:
        models = [('knn', 'K-Nearest Neighbors')]  # Default
    
    return models


def get_happiness_interpretation(score):
    """Get interpretation text based on happiness score"""
    if score >= 8:
        return {
            'level': 'Very High',
            'color': '#2ecc71',
            'message': 'Excellent! You have a very high happiness index. Keep maintaining your positive lifestyle habits!'
        }
    elif score >= 6:
        return {
            'level': 'High',
            'color': '#27ae60',
            'message': 'Good! You have a high happiness index. Continue with your current positive habits.'
        }
    elif score >= 4:
        return {
            'level': 'Moderate',
            'color': '#f39c12',
            'message': 'Moderate happiness level. Consider improving sleep quality, reducing stress, or increasing exercise.'
        }
    else:
        return {
            'level': 'Low',
            'color': '#e74c3c',
            'message': 'Low happiness level. Consider consulting with a mental health professional and focusing on self-care.'
        }


def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">😊 Happiness Index Prediction System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Model Selection")
        
        # Feature selection option
        st.subheader("📊 Feature Selection")
        use_all_features = st.radio(
            "Model Type",
            options=[False, True],
            format_func=lambda x: "All Features (No Selection)" if x else "With Feature Selection",
            index=0 if not st.session_state.use_all_features else 1,
            help="Choose whether to use model trained with all features or with feature selection"
        )
        st.session_state.use_all_features = use_all_features
        
        if use_all_features:
            st.info("ℹ️ Using model trained with ALL features (no feature selection)")
        else:
            st.info("ℹ️ Using model trained with feature selection")
        
        st.markdown("---")
        
        # Get available models based on feature selection choice
        available_models = get_available_models(use_all_features=use_all_features)
        
        if not available_models:
            st.warning(f"No models found for {'all features' if use_all_features else 'feature selection'} mode")
            st.info("Please train models first or switch to the other mode")
        else:
            # Model selection
            model_options = {name: key for key, name in available_models}
            selected_model_name = st.selectbox(
                "Select Model",
                options=list(model_options.keys()),
                index=0
            )
            selected_model_key = model_options[selected_model_name]
            
            # Load model button
            if st.button("🔄 Load Model", type="primary"):
                with st.spinner("Loading model..."):
                    st.session_state.predictor = load_model(selected_model_key, use_all_features=use_all_features)
                    st.session_state.selected_model = selected_model_key
                    if st.session_state.predictor:
                        st.session_state.model_loaded = True
                        model_type_text = " (All Features)" if use_all_features else " (Feature Selection)"
                        st.success(f"✅ {selected_model_name}{model_type_text} loaded successfully!")
                    else:
                        st.session_state.model_loaded = False
        
        # Model info
        if st.session_state.model_loaded and st.session_state.predictor:
            st.markdown("---")
            st.subheader("📊 Model Information")
            
            try:
                info = st.session_state.predictor.get_model_info()
                st.write(f"**Model Type:** {info['model_type']}")
                st.write(f"**Model Name:** {info['model_name']}")
                st.write(f"**Features Used:** {len([f for f in info['features'] if f != 'Happiness_Index(1-10)'])}")
                st.write(f"**Feature Selection:** {'No (All Features)' if st.session_state.use_all_features else 'Yes'}")
            except:
                st.info("Model information not available")
    
    # Main content
    if not st.session_state.model_loaded:
        st.warning("⚠️ Please select a model and click 'Load Model' in the sidebar first.")
        
        # Show instructions
        st.markdown("""
        ## 📋 Instructions
        
        1. **Select Model**: Choose a regression model from the sidebar
        2. **Load Model**: Click the "Load Model" button
        3. **Input Data**: Fill in the form below with lifestyle information
        4. **Get Prediction**: Click "Predict Happiness Index" to get results
        
        ## 🔍 Features Used
        
        The model uses the following features to predict Happiness Index:
        - **Age**: Age of the person
        - **Daily Screen Time**: Hours spent on screen per day
        - **Sleep Quality**: Sleep quality score (1-10)
        - **Stress Level**: Stress level score (1-10)
        - **Days Without Social Media**: Days without social media
        - **Exercise Frequency**: Exercise frequency per week
        - **Gender**: Gender (Male/Female/Other)
        - **Social Media Platform**: Primary social media platform
        
        ## 📊 Model Performance
        
        Based on our evaluation:
        - **Best Model**: K-Nearest Neighbors (kNN)
        - **RMSE**: 0.92 (error ~0.92 points on 0-10 scale)
        - **R² Score**: 0.64 (explains 64% of variance)
        """)
        
        return
    
    # Input form
    st.header("📝 Input Form")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input(
            "Age",
            min_value=10,
            max_value=100,
            value=25,
            help="Age of the person"
        )
        
        daily_screen_time = st.number_input(
            "Daily Screen Time (hours)",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5,
            help="Hours spent on screen per day"
        )
        
        sleep_quality = st.slider(
            "Sleep Quality (1-10)",
            min_value=1,
            max_value=10,
            value=7,
            help="Sleep quality score (1 = Poor, 10 = Excellent)"
        )
        
        stress_level = st.slider(
            "Stress Level (1-10)",
            min_value=1,
            max_value=10,
            value=5,
            help="Stress level score (1 = Low, 10 = High)"
        )
    
    with col2:
        days_without_social_media = st.number_input(
            "Days Without Social Media",
            min_value=0.0,
            max_value=30.0,
            value=2.0,
            step=0.5,
            help="Days without social media"
        )
        
        exercise_frequency = st.number_input(
            "Exercise Frequency (per week)",
            min_value=0.0,
            max_value=7.0,
            value=3.0,
            step=0.5,
            help="Exercise frequency per week"
        )
        
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"],
            help="Gender"
        )
        
        social_media_platform = st.selectbox(
            "Social Media Platform",
            ["Facebook", "Instagram", "TikTok", "YouTube", "X (Twitter)", "LinkedIn"],
            help="Primary social media platform"
        )
    
    # Prediction button
    if st.button("🔮 Predict Happiness Index", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            try:
                # Make prediction
                result = st.session_state.predictor.predict_single(
                    age=age,
                    daily_screen_time=daily_screen_time,
                    sleep_quality=sleep_quality,
                    stress_level=stress_level,
                    days_without_social_media=days_without_social_media,
                    exercise_frequency=exercise_frequency,
                    gender=gender,
                    social_media_platform=social_media_platform
                )
                
                predicted_score = result['predicted_happiness_index']
                interpretation = get_happiness_interpretation(predicted_score)
                
                # Display results
                st.header("🎯 Prediction Results")
                
                # Main prediction card
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h2>Predicted Happiness Index</h2>
                        <div class="happiness-score" style="color: {interpretation['color']}">
                            {predicted_score:.2f}/10
                        </div>
                        <h3 style="color: {interpretation['color']}">{interpretation['level']} Happiness</h3>
                        <p>{interpretation['message']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visual gauge
                st.subheader("📊 Happiness Score Gauge")
                
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = predicted_score,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Happiness Index"},
                    delta = {'reference': 5, 'position': "top"},
                    gauge = {
                        'axis': {'range': [None, 10]},
                        'bar': {'color': interpretation['color']},
                        'steps': [
                            {'range': [0, 4], 'color': "lightgray"},
                            {'range': [4, 6], 'color': "gray"},
                            {'range': [6, 8], 'color': "lightgreen"},
                            {'range': [8, 10], 'color': "green"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 9
                        }
                    }
                ))
                
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Input data summary
                st.subheader("📋 Input Summary")
                
                input_df = pd.DataFrame([result['input_data']])
                st.dataframe(input_df, use_container_width=True)
                
                # Feature impact visualization
                st.subheader("💡 Feature Impact Analysis")
                
                # Create a simple visualization showing which features might be affecting happiness
                feature_impact = {
                    'Sleep Quality': sleep_quality / 10 * 100,
                    'Stress Level (inverse)': (10 - stress_level) / 10 * 100,
                    'Exercise Frequency': min(exercise_frequency / 7 * 100, 100),
                    'Screen Time (inverse)': max((10 - daily_screen_time) / 10 * 100, 0)
                }
                
                impact_df = pd.DataFrame({
                    'Factor': list(feature_impact.keys()),
                    'Positive Impact (%)': list(feature_impact.values())
                })
                
                fig_impact = px.bar(
                    impact_df,
                    x='Factor',
                    y='Positive Impact (%)',
                    title="Lifestyle Factors Impact on Happiness",
                    color='Positive Impact (%)',
                    color_continuous_scale='Greens'
                )
                fig_impact.update_layout(height=400)
                st.plotly_chart(fig_impact, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.info("Make sure the model is properly loaded and all required features are provided.")
    
    # Additional information
    st.markdown("---")
    



if __name__ == "__main__":
    main()


