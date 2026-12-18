import streamlit as st
import pandas as pd
import joblib
model= joblib.load("Xgb_credit_model.pkl")
encoder= {col: joblib.load(f"{col}_encoder.pkl") for col in ["Sex","Saving accounts","Checking account","Housing"]}
st.title("Credit Risk Detection App")
st.write("Enter applicant information to predict wheather credit risk is good or bad")
Age=st.number_input("Age",min_value=18,max_value=80,value=30)
Sex=st.selectbox("Sex",["male","female"])
job= st.number_input("Job (0-3)",min_value=0,max_value=3,value=1)
housing= st.selectbox("Housing",["own","rent","free"])
saving_accounts= st.selectbox("Saving accounts",['little', 'moderate', 'quite rich', 'rich'])
checking_accounts= st.selectbox("Checking accounts",['moderate', 'little', 'rich'])
credit_amount= st.number_input('credit amount',min_value=0,value=1000)
duration= st.number_input('Duration (months)',min_value=1,value=12)


st.write("Known classes:", encoder['Sex'].classes_)

input_df= pd.DataFrame({
    "Age":[Age],
    "Sex":[encoder['Sex'].transform([Sex])[0]],
           "Job":[job],
           "Housing":[encoder['Housing'].transform([housing])[0]],
           "Saving accounts":[encoder["Saving accounts"].transform([saving_accounts])[0]],
           "Checking account":[encoder["Checking account"].transform([checking_accounts])[0]],
           "Credit amount":[credit_amount],
           "Duration": [duration]
})

if st.button("Predict Risk"):
    pred= model.predict(input_df)[0]

    if pred==1:
        st.success("The predicted credit risk is **Good**")
    else:
        st.error("The predicted credit risk is **Bad**")