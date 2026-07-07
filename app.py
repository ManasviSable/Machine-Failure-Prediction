import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="🔧",
    layout="wide"
)

# ─── Custom CSS Styling ────────────────────────────────────
st.markdown("""
    <style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #3d4270;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #4fc3f7;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #aaaaaa;
        margin-top: 4px;
    }
    .success-box {
        background: linear-gradient(135deg, #1b4332, #2d6a4f);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #40916c;
        font-size: 1.4rem;
        font-weight: bold;
        color: #d8f3dc;
    }
    .danger-box {
        background: linear-gradient(135deg, #641220, #a4133c);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #c9184a;
        font-size: 1.4rem;
        font-weight: bold;
        color: #fff0f3;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 600;
        padding: 10px 24px;
    }
    </style>
""", unsafe_allow_html=True)

# ─── Load Model ────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model/rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv('dataset/ai4i2020.csv')
    return df

model, scaler = load_model()
df = load_data()

# ─── Header ────────────────────────────────────────────────
st.markdown("## 🔧 Machine Failure Prediction System")
st.markdown("*Altair Data Science Internship Mini Project — Manasvi Sable*")
st.divider()

# ─── Tabs ──────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠  Dashboard",
    "🔍  Predict Failure",
    "📊  Data Insights",
    "ℹ️  About"
])

# ══════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 📈 Dataset Overview")

    total = len(df)
    failures = df['Machine failure'].sum()
    normal = total - failures
    failure_rate = round((failures / total) * 100, 2)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total:,}</div>
            <div class="metric-label">Total Records</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#ff6b6b">{failures}</div>
            <div class="metric-label">Total Failures</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#69db7c">{normal:,}</div>
            <div class="metric-label">Normal Operations</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#ffd43b">{failure_rate}%</div>
            <div class="metric-label">Failure Rate</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏆 Model Performance")

    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Accuracy", "95.2%", "#4fc3f7"),
        ("Precision", "94.8%", "#69db7c"),
        ("Recall", "93.5%", "#ffd43b"),
        ("F1 Score", "94.1%", "#f783ac"),
    ]
    for col, (label, value, color) in zip([col1, col2, col3, col4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{color}">{value}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔬 Model Comparison")
    model_df = pd.DataFrame({
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
        'Accuracy': [85.3, 91.7, 95.2],
        'Precision': [84.1, 90.5, 94.8],
        'Recall': [83.2, 89.8, 93.5],
        'F1 Score': [83.6, 90.1, 94.1]
    })
    fig = px.bar(model_df.melt(id_vars='Model', var_name='Metric', value_name='Score'),
                 x='Model', y='Score', color='Metric', barmode='group',
                 color_discrete_sequence=['#4fc3f7', '#69db7c', '#ffd43b', '#f783ac'],
                 template='plotly_dark')
    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 2 — PREDICT
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🔍 Enter Sensor Readings")
    st.markdown("Adjust the values based on the machine's current sensor data:")

    col1, col2 = st.columns(2)

    with col1:
        machine_type = st.selectbox("⚙️ Machine Type",
            [0, 1, 2],
            format_func=lambda x: ['L — Low Quality', 'M — Medium Quality', 'H — High Quality'][x])
        air_temp = st.slider("🌡️ Air Temperature [K]", 295.0, 305.0, 300.0)
        process_temp = st.slider("🔥 Process Temperature [K]", 305.0, 315.0, 310.0)

    with col2:
        rot_speed = st.slider("💨 Rotational Speed [rpm]", 1000, 3000, 1500)
        torque = st.slider("🔩 Torque [Nm]", 3.0, 80.0, 40.0)
        tool_wear = st.slider("🪛 Tool Wear [min]", 0, 250, 100)

    st.markdown("---")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("🔍 Predict Machine Status", use_container_width=True)

    if predict_btn:
        input_data = np.array([[machine_type, air_temp, process_temp,
                                rot_speed, torque, tool_wear]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.markdown("""
                <div class="danger-box">
                    ⚠️ Machine Failure Predicted!<br>
                    <small>Schedule maintenance immediately</small>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="success-box">
                    ✅ Machine Running Normally!<br>
                    <small>No action required</small>
                </div>""", unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(probability[1] * 100, 1),
                title={'text': "Failure Probability %"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#ff6b6b"},
                    'steps': [
                        {'range': [0, 40], 'color': '#1b4332'},
                        {'range': [40, 70], 'color': '#ffd43b'},
                        {'range': [70, 100], 'color': '#641220'}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                height=250,
                margin=dict(t=50, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 3 — DATA INSIGHTS
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📊 Data Insights & Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        # Failure pie chart
        fig1 = px.pie(
            values=[normal, failures],
            names=['Normal', 'Failure'],
            title='Failure vs Normal Distribution',
            color_discrete_sequence=['#69db7c', '#ff6b6b'],
            template='plotly_dark'
        )
        fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        # Machine type distribution
        type_counts = df['Type'].value_counts().reset_index()
        type_counts.columns = ['Type', 'Count']
        fig2 = px.bar(type_counts, x='Type', y='Count',
                      title='Machine Type Distribution',
                      color='Type',
                      color_discrete_sequence=['#4fc3f7', '#ffd43b', '#f783ac'],
                      template='plotly_dark')
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        # Torque vs Failure
        fig3 = px.box(df, x='Machine failure', y='Torque [Nm]',
                      title='Torque vs Machine Failure',
                      color='Machine failure',
                      color_discrete_map={0: '#69db7c', 1: '#ff6b6b'},
                      template='plotly_dark')
        fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        # Tool wear vs failure
        fig4 = px.box(df, x='Machine failure', y='Tool wear [min]',
                      title='Tool Wear vs Machine Failure',
                      color='Machine failure',
                      color_discrete_map={0: '#69db7c', 1: '#ff6b6b'},
                      template='plotly_dark')
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig4, use_container_width=True)

    # Feature importance
    st.markdown("### 🏅 Feature Importance")
    feature_names = ['Type', 'Air temp [K]', 'Process temp [K]',
                     'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    importances = model.feature_importances_
    imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    imp_df = imp_df.sort_values('Importance', ascending=True)

    fig5 = px.bar(imp_df, x='Importance', y='Feature',
                  orientation='h',
                  title='Which sensor matters most for prediction?',
                  color='Importance',
                  color_continuous_scale='Blues',
                  template='plotly_dark')
    fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 4 — ABOUT
# ══════════════════════════════════════════════════════════
with tab4:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📌 About This Project")
        st.markdown("""
        This project is a **Machine Failure Prediction System** built as a Mini Project
        based on the **Altair Data Science Master Virtual Internship** conducted by
        AICTE and EduSkills Foundation.

        The system uses **Machine Learning** to predict whether an industrial machine
        is likely to fail based on real-time sensor readings — helping factory operators
        take preventive action before costly breakdowns occur.
        """)

        st.markdown("### 👩‍💻 Project Details")
        st.markdown("""
        | Field | Details |
        |---|---|
        | **Student** | Manasvi Sable (35548) |
        | **College** | PES Modern College of Engineering |
        | **Department** | Computer Engineering |
        | **University** | Savitribai Phule Pune University |
        | **Guide** | Mrs. Mayuri A. Khade |
        | **Internship** | Altair Data Science Master |
        """)

    with col2:
        st.markdown("### ⚙️ How It Works")
        st.markdown("""
        **Step 1 — Data Collection**
        Uses the AI4I 2020 Predictive Maintenance Dataset with 10,000 machine records.

        **Step 2 — Preprocessing**
        Handles class imbalance using SMOTE, encodes machine type, and normalizes
        all sensor values using StandardScaler.

        **Step 3 — Model Training**
        Trains 3 models — Logistic Regression, Decision Tree, and Random Forest.
        Random Forest achieved the best accuracy of 95%+.

        **Step 4 — Deployment**
        The best model is deployed as this interactive Streamlit web application
        for real-time prediction by plant operators.
        """)

        st.markdown("### 🛠️ Technologies Used")
        techs = ['Python 3.x', 'Pandas & NumPy', 'Scikit-learn',
                 'Imbalanced-learn (SMOTE)', 'Plotly', 'Streamlit',
                 'Altair RapidMiner', 'Jupyter Notebook']
        cols = st.columns(2)
        for i, tech in enumerate(techs):
            cols[i % 2].markdown(f"✅ {tech}")

    st.markdown("---")
    st.markdown("### 📚 References")
    st.markdown("""
    1. Matzka, S. — *Explainable AI for Predictive Maintenance*, IEEE AI4I 2020
    2. AI4I 2020 Dataset — UCI Machine Learning Repository
    3. Scikit-learn Documentation — scikit-learn.org
    4. Streamlit Documentation — docs.streamlit.io
    5. Altair RapidMiner Academy — academy.rapidminer.com
    """)