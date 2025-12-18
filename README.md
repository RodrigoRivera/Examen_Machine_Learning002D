# Proyecto: Predicción de Riesgo de Incumplimiento de Crédito
**Asignatura:** Machine Learning_002
**Alumno:** Rodrigo Rivera

---------------------------------------------------------------

# Descripción General

Este proyecto implementa un pipeline completo de Machine Learning para predecir la probabilidad de incumplimiento de crédito (default) de un cliente, utilizando el dataset **Home Credit Default Risk**.

El desarrollo sigue estrictamente la metodología **CRISP-DM**, cubriendo todas sus fases:
1.  **Comprensión del negocio:** Definición de objetivos y métricas.
2.  **Comprensión de los datos:** Análisis Exploratorio (EDA).
3.  **Preparación de los datos:** Integración de múltiples fuentes y limpieza.
4.  **Modelado:** Entrenamiento con manejo de desbalance.
5.  **Evaluación:** Métricas técnicas y de negocio.
6.  **Despliegue:** Aplicación web interactiva.

**El modelo final se expone mediante una interfaz web desarrollada con Streamlit, permitiendo a los ejecutivos evaluar solicitudes de crédito en tiempo real de manera visual e intuitiva.**

---------------------------------------------------------------

# Objetivo del Proyecto

**Construir un sistema predictivo que:**
* Estime la probabilidad de default de un solicitante basándose en su perfil actual e historial crediticio.
* Clasifique automáticamente la solicitud en **"Aprobar"** o **"Rechazar"**.
* Maneje el fuerte desbalance de clases inherente a los datos financieros.
* Permita su uso a través de una interfaz gráfica funcional.

---------------------------------------------------------------

# Estructura del Proyecto

```text
Examen_Ml_Rodrigo/
│
├── artifacts/                  # Modelos serializados y metadatos
│   ├── modelo_rf.pkl           # Modelo Random Forest entrenado
│   └── columnas_entrenamiento.pkl
│
├── data/                       # Datos (Ignorados por git debido al peso)
│   ├── application_.parquet    # Tabla principal
│   ├── bureau.parquet          # Historial externo
│   └── datos_procesados.parquet
│
├── 01_data_understanding/      # Fase 1: Análisis
│   ├── src_eda.py              # Script de análisis exploratorio
│   └── distribucion_target.png # Gráfico de desbalance
│
├── 02_data_preparation/        # Fase 2: Ingeniería de Características
│   └── src_data_prep.py        # Script de integración (Merge + Agregaciones)
│
├── 03_modeling/                # Fase 3: Entrenamiento
│   └── src_train.py            # Entrenamiento del modelo
│
├── 04_evaluation/              # Fase 4: Métricas y Visualización
│   ├── src_evaluation.py       # Script de generación de reportes
│   ├── matriz_confusion.png    # Evidencia visual
│   └── importancia_variables.png
│
├── 05_deployment/              # Fase 5: Despliegue Productivo
│   └── app.py                  # Aplicación Web (Streamlit)
│
├── requirements.txt            # Dependencias del proyecto
└── README.md                   # Documentación principal