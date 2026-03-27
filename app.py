import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="HR Attrition Analysis", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    </style>
    """, unsafe_allow_html=True)

st.title("HR Attrition: Data Science Lifecycle")
st.markdown("---")

st.sidebar.header("Phase 2: Data Acquisition")
uploaded_file = st.sidebar.file_uploader("Upload HR-Attrition.csv", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Business Understanding", 
        "3. Data Preparation", 
        "4. Exploratory Analysis", 
        "5. Modeling", 
        "6. Prediction Tool"
    ])

    with tab1:
        st.header("Phase 1: Business Understanding")
        st.info("Objective: Identify predictors that correlate with employee attrition to improve retention strategies.")
        st.write("Predictors analyzed: Age, Monthly Income, Overtime, and Job Satisfaction.")

    with tab2:
        st.header("Phase 3: Data Preparation")
        df_clean = df.drop(columns=['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber'], errors='ignore')
        st.dataframe(df_clean.head())
        st.success(f"Data loaded: {df_clean.shape[0]} records, {df_clean.shape[1]} features.")

    with tab3:
        st.header("Phase 4: Exploratory Data Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Correlation Analysis")
            df_corr = df_clean.copy()
            df_corr['Attrition'] = df_corr['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
            df_corr['OverTime'] = df_corr['OverTime'].apply(lambda x: 1 if x == 'Yes' else 0)
            
            corr = df_corr.select_dtypes(include=['number']).corr()['Attrition'].sort_values()
            fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
            corr.plot(kind='barh', ax=ax_corr, color='#3498db')
            st.pyplot(fig_corr)

        with col2:
            st.subheader("Age Distribution")
            fig_age, ax_age = plt.subplots()
            sns.kdeplot(data=df, x='Age', hue='Attrition', fill=True, palette='viridis', ax=ax_age)
            st.pyplot(fig_age)

    with tab4:
        st.header("Phase 5: Modeling and Evaluation")
        le = LabelEncoder()
        df_ml = df_clean.copy()
        for col in df_ml.select_dtypes(include=['object']).columns:
            df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        
        X = df_ml.drop('Attrition', axis=1)
        y = df_ml['Attrition']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        acc = rf.score(X_test, y_test)
        
        st.metric(label="Model Accuracy", value=f"{acc*100:.2f}%")
        
        st.subheader("Top Predictors")
        feat_importances = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
        fig_feat, ax_feat = plt.subplots()
        feat_importances.sort_values().plot(kind='barh', color='#2ecc71', ax=ax_feat)
        st.pyplot(fig_feat)

    with tab5:
        st.header("Phase 6: Deployment")
        c1, c2, c3 = st.columns(3)
        with c1:
            age_input = st.slider("Age", 18, 60, 30)
            overtime_input = st.selectbox("Overtime", ["Yes", "No"])
        with c2:
            income_input = st.number_input("Monthly Income", value=5000)
            satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
        with c3:
            dist_input = st.slider("Distance From Home", 1, 30, 5)
            working_years = st.slider("Total Working Years", 0, 40, 10)

        risk_score = 0
        if overtime_input == "Yes": risk_score += 40
        if income_input < 3000: risk_score += 30
        if satisfaction < 2: risk_score += 20
        if age_input < 25: risk_score += 10
        
        st.markdown("---")
        if risk_score > 50:
            st.error("High Attrition Risk")
        else:
            st.success("Low Attrition Risk")

else:
    st.warning("Upload the HR-Attrition.csv file to begin.")