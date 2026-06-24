import streamlit as st
import pandas as pd
from streamlit import selectbox
import joblib
model=joblib.load(("loan_model.pkl"))
st.set_page_config(
    page_title="Loan Prediction Dashboard",
    layout="wide")
st.title("Loan Prediction Dashboard")
df=pd.read_csv("loan_prediction.csv")
st.sidebar.header("About")
st.sidebar.info("""Loan Approval Prediction Dashboard
                Model: Random Forest Classifier
                Features: 14
                Built using Streamlit and scikit-learn""")
page= st.sidebar.selectbox("Navigation",["Home","EDA","Prediction"])
if page=="Home":
    st.title("Loan prediction dashboard")
    st.write(df.head())
    col1,col2=st.columns(2)
    with col1:
        st.metric("Rows",df.shape[0])
    with col2:
        st.metric("Columns",df.shape[1])
    st.subheader("Dataset information")
elif page=="EDA":
    st.title("Exploratory Data Analysis")
    st.write(df.describe())
    s_columns= st.selectbox("Choose a column",df.columns)
    st.write(df[s_columns])
    st.bar_chart(df[s_columns])
    st.subheader("Missing values")
    missing_values= df.isnull().sum()
    st.write(missing_values)
elif page=="Prediction":
    st.title("Loan Prediction")
    dependents=st.number_input("Number of Dependents", min_value=0, max_value=20)
    education=st.selectbox("Education",["Graduate","Not Graduate"])
    education=1 if education=="Graduate" else 0
    self_employed=st.selectbox("Self Employed",["Yes","No"])
    self_employed=1 if self_employed=="Yes" else 0
    income_annum=st.number_input("Income")
    loan_amount=st.number_input("Loan Amount")
    loan_term=st.number_input("loan term")
    cibil_category=st.selectbox("CIBIL_category",["Poor","Fair","Good","Very Good","Excellent"])
    cibil_map={"Poor":1,"Fair":2,"Good":3,"Very Good":4,"Excellent":5}
    cibil_category=cibil_map[cibil_category]
    residential_assets_value= st.number_input("Residential Assets Value")
    commercial_assets_value= st.number_input("Commercial Assets Value")
    luxury_assets_value= st.number_input("Luxury Assets Value")
    bank_asset_value= st.number_input("Bank Assets Value")
    loan_to_income_ratio= (loan_amount/income_annum
                           if income_annum!=0 else 0)
    total_assets=(residential_assets_value+commercial_assets_value+luxury_assets_value+bank_asset_value)
    asset_to_loan_ratio=(total_assets/loan_amount
                         if loan_amount!=0 else 0)

    input_data = pd.DataFrame({
        'no_of_dependents': [dependents],
        'education': [education],
        'self_employed': [self_employed],
        'income_annum': [income_annum],
        'loan_amount': [loan_amount],
        'loan_term': [loan_term],
        'cibil_category': [cibil_category],
        'residential_assets_value': [residential_assets_value],
        'commercial_assets_value': [commercial_assets_value],
        'luxury_assets_value': [luxury_assets_value],
        'bank_asset_value': [bank_asset_value],
        'loan_to_income_ratio': [loan_to_income_ratio],
        'total_assets': [total_assets],
        'asset_to_loan_ratio': [asset_to_loan_ratio]
    })

    if st.button("Predict"):
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)
        approval_prob = max(probability[0][0])*100
        rejection_prob = max(probability[0][1])*100
        if prediction[0]==0:
            st.success("Loan Approved")
        else:
            st.error("Loan Denied")
        st.info(f"Approval Probability: {approval_prob:.2f}%")
        st.info(f"Rejection Probability: {rejection_prob:.2f}%")
