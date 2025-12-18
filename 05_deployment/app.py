import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Sistema de Riesgo Crediticio", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("../artifacts/modelo_rf.pkl")
    features = joblib.load("../artifacts/columnas_entrenamiento.pkl")
    return model, features

try:
    model, model_features = load_artifacts()
    st.success("Sistema cargado correctamente.")
except:
    st.error("No se encontraron los archivos del modelo en /artifacts. Ejecuta el paso 4 primero.")
    st.stop()

st.title("Evaluación de Riesgo de Crédito (ML)")
st.markdown("Ingrese los datos del solicitante para evaluar la probabilidad de default.")

col1, col2 = st.columns(2)

with col1:
    amt_income = st.number_input("Ingresos Totales ($)", min_value=0, value=150000)
    amt_credit = st.number_input("Monto del Crédito Solicitado ($)", min_value=0, value=500000)
    days_employed = st.number_input("Días Empleado (negativo)", max_value=0, value=-1000)

with col2:
    ext_source_2 = st.slider("Score Externo 2 (Normalizado)", 0.0, 1.0, 0.5)
    ext_source_3 = st.slider("Score Externo 3 (Normalizado)", 0.0, 1.0, 0.5)
    days_birth = st.number_input("Días de nacimiento (edad en días, negativo)", max_value=0, value=-12000)

if st.button("Calcular Riesgo"):
    input_data = pd.DataFrame(0, index=[0], columns=model_features)
    
    if 'AMT_INCOME_TOTAL' in input_data.columns: input_data['AMT_INCOME_TOTAL'] = amt_income
    if 'AMT_CREDIT' in input_data.columns: input_data['AMT_CREDIT'] = amt_credit
    if 'EXT_SOURCE_2' in input_data.columns: input_data['EXT_SOURCE_2'] = ext_source_2
    if 'EXT_SOURCE_3' in input_data.columns: input_data['EXT_SOURCE_3'] = ext_source_3
    if 'DAYS_BIRTH' in input_data.columns: input_data['DAYS_BIRTH'] = days_birth

    probabilidad = model.predict_proba(input_data)[:, 1][0]
    prediccion = model.predict(input_data)[0]
    

    st.divider()
    col_res1, col_res2 = st.columns(2)
    
    with col_res1:
        st.metric(label="Probabilidad de Incumplimiento", value=f"{probabilidad:.2%}")
    
    with col_res2:
        if probabilidad > 0.5: 
            st.error("RECOMENDACIÓN: RECHAZAR SOLICITUD")
        else:
            st.success("RECOMENDACIÓN: APROBAR SOLICITUD")