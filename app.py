# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Iris Virginica Classifier",
    page_icon="🌸",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load the trained model and scaler"""
    try:
        model_data = joblib.load('iris_model.joblib')
        return model_data['model'], model_data['scaler']
    except FileNotFoundError:
        st.error("Model file not found. Please run model.py first to train the model.")
        st.stop()

@st.cache_data
def load_iris_data():
    """Load Iris dataset for visualization"""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df, iris.feature_names

def main():
    # Load model and data
    model, scaler = load_model()
    df, feature_names = load_iris_data()
    
    # Title
    st.title("🌸 Iris Virginica Classifier")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("About")
        st.write("""
        This application uses a machine learning model to classify whether 
        an Iris flower is **Iris virginica** or not.
        
        The model was trained on the famous Iris dataset using features:
        - Sepal length (cm)
        - Sepal width (cm)
        - Petal length (cm)
        - Petal width (cm)
        """)
        
        st.markdown("---")
        st.header("Model Information")
        st.write(f"Model type: {type(model).__name__}")
        
        if hasattr(model, 'coef_'):
            st.subheader("Feature Coefficients")
            coef_df = pd.DataFrame({
                'Feature': feature_names,
                'Coefficient': np.abs(model.coef_[0])
            })
            st.dataframe(coef_df)
    
    # Main content area with tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Make Prediction", 
        "📊 Data Visualization", 
        "📈 Model Performance",
        "ℹ️ Dataset Info"
    ])
    
    # Tab 1: Make Prediction
    with tab1:
        st.header("Make a Prediction")
        st.write("Enter the flower measurements or use the sliders:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            sepal_length = st.slider(
                "Sepal Length (cm)",
                min_value=4.0,
                max_value=8.0,
                value=5.8,
                step=0.1
            )
            sepal_width = st.slider(
                "Sepal Width (cm)",
                min_value=2.0,
                max_value=4.5,
                value=3.0,
                step=0.1
            )
        
        with col2:
            petal_length = st.slider(
                "Petal Length (cm)",
                min_value=1.0,
                max_value=7.0,
                value=4.5,
                step=0.1
            )
            petal_width = st.slider(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=2.5,
                value=1.5,
                step=0.1
            )
        
        # Quick presets
        st.markdown("---")
        st.subheader("Quick Presets")
        col3, col4, col5 = st.columns(3)
        
        with col3:
            if st.button("Typical Setosa"):
                sepal_length, sepal_width = 5.0, 3.4
                petal_length, petal_width = 1.5, 0.2
                st.rerun()
                
        with col4:
            if st.button("Typical Versicolor"):
                sepal_length, sepal_width = 5.9, 2.8
                petal_length, petal_width = 4.3, 1.3
                st.rerun()
                
        with col5:
            if st.button("Typical Virginica"):
                sepal_length, sepal_width = 6.6, 3.0
                petal_length, petal_width = 5.5, 2.0
                st.rerun()
        
        # Make prediction
        if st.button("🔍 Classify Flower", type="primary"):
            # Prepare input
            input_data = np.array([[sepal_length, sepal_width, 
                                   petal_length, petal_width]])
            input_scaled = scaler.transform(input_data)
            
            # Get prediction and probability
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            # Display results
            st.markdown("---")
            st.header("Prediction Results")
            
            col6, col7 = st.columns(2)
            
            with col6:
                if prediction == 1:
                    st.success("✅ This flower IS Iris virginica!")
                else:
                    st.info("❌ This flower is NOT Iris virginica")
            
            with col7:
                # Probability gauge
                prob_virginica = probability[1] * 100
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_virginica,
                    title={'text': "Probability of being Virginica"},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 100], 'color': "lightblue"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            # Feature comparison
            st.subheader("Your Input vs Dataset Statistics")
            input_df = pd.DataFrame({
                'Feature': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
                'Your Input': [sepal_length, sepal_width, petal_length, petal_width],
                'Virginica Avg': [6.588, 2.974, 5.552, 2.026],
                'Other Avg': [5.472, 3.433, 2.965, 1.068]
            })
            
            fig = px.bar(
                input_df.melt(id_vars=['Feature'], var_name='Type', value_name='Value'),
                x='Feature',
                y='Value',
                color='Type',
                barmode='group',
                title='Feature Comparison'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Tab 2: Data Visualization
    with tab2:
        st.header("Exploratory Data Analysis")
        
        # Scatter plot
        st.subheader("Feature Relationships")
        x_axis = st.selectbox("X-axis feature", feature_names, index=2)
        y_axis = st.selectbox("Y-axis feature", feature_names, index=3)
        
        # Create binary target for coloring
        df['is_virginica'] = df['species_name'] == 'virginica'
        
        fig = px.scatter(
            df,
            x=x_axis,
            y=y_axis,
            color='is_virginica',
            color_discrete_map={True: 'red', False: 'blue'},
            labels={'is_virginica': 'Is Virginica'},
            title=f'{x_axis} vs {y_axis}'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Distribution plots
        st.subheader("Feature Distributions")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for idx, feature in enumerate(feature_names):
            ax = axes[idx//2, idx%2]
            for species, color in [('virginica', 'red'), 
                                  ('versicolor', 'green'), 
                                  ('setosa', 'blue')]:
                data = df[df['species_name'] == species][feature]
                ax.hist(data, alpha=0.5, label=species, color=color, bins=10)
            ax.set_xlabel(feature)
            ax.set_ylabel('Frequency')
            ax.legend()
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Pair plot
        st.subheader("Pair Plot")
        fig = px.scatter_matrix(
            df,
            dimensions=feature_names,
            color='species_name',
            title='Scatter Matrix of All Features'
        )
        fig.update_layout(height=800)
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: Model Performance
    with tab3:
        st.header("Model Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Confusion Matrix")
            # We'll simulate test data for visualization
            from sklearn.model_selection import train_test_split
            
            iris = load_iris()
            X = iris.data
            y = (iris.target == 2).astype(int)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            X_test_scaled = scaler.transform(X_test)
            y_pred = model.predict(X_test_scaled)
            
            cm = confusion_matrix(y_test, y_pred)
            
            fig = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual"),
                x=['Not Virginica', 'Virginica'],
                y=['Not Virginica', 'Virginica'],
                title="Confusion Matrix"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("ROC Curve")
            y_scores = model.predict_proba(X_test_scaled)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_scores)
            roc_auc = auc(fpr, tpr)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f'ROC curve (AUC = {roc_auc:.2f})',
                mode='lines'
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                name='Random',
                mode='lines',
                line=dict(dash='dash')
            ))
            fig.update_layout(
                title='ROC Curve',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Precision-Recall curve
        st.subheader("Precision-Recall Curve")
        precision, recall, _ = precision_recall_curve(y_test, y_scores)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name='Precision-Recall curve'
        ))
        fig.update_layout(
            title='Precision-Recall Curve',
            xaxis_title='Recall',
            yaxis_title='Precision'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Metrics summary
        st.subheader("Performance Summary")
        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, 
                                      target_names=['Not Virginica', 'Virginica'],
                                      output_dict=True)
        
        metrics_df = pd.DataFrame(report).transpose()
        st.dataframe(metrics_df.style.highlight_max(axis=0))
    
    # Tab 4: Dataset Info
    with tab4:
        st.header("Dataset Information")
        
        st.write("""
        ### About the Iris Dataset
        
        The Iris flower dataset is one of the most famous datasets in machine learning, 
        introduced by Ronald Fisher in 1936. It contains measurements of 150 iris flowers 
        from three different species.
        
        ### Features
        - **Sepal Length**: Length of the sepal in centimeters
        - **Sepal Width**: Width of the sepal in centimeters
        - **Petal Length**: Length of the petal in centimeters
        - **Petal Width**: Width of the petal in centimeters
        
        ### Species Distribution
        """)
        
        # Show dataset statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Sample Data")
            st.dataframe(df.head(10))
        
        with col2:
            st.subheader("Class Distribution")
            species_count = df['species_name'].value_counts()
            
            fig = px.pie(
                values=species_count.values,
                names=species_count.index,
                title='Distribution of Iris Species'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())
        
        # Feature statistics by species
        st.subheader("Statistics by Species")
        for species in df['species_name'].unique():
            st.write(f"**{species.capitalize()}**")
            species_stats = df[df['species_name'] == species][feature_names].describe()
            st.dataframe(species_stats)

if __name__ == "__main__":
    main()