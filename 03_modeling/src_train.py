import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

def main():
    print(">>> Cargando datos procesados...")
    df = pd.read_parquet("../data/datos_procesados.parquet")
    
    y = df['TARGET']
    X = df.drop(columns=['TARGET', 'SK_ID_CURR']) 
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(">>> Entrenando modelo (RandomForest con manejo de desbalance)...")
    model = RandomForestClassifier(n_estimators=100, 
                                   max_depth=12, 
                                   class_weight='balanced', 
                                   random_state=42,
                                   n_jobs=-1)
    model.fit(X_train, y_train)
    
    print(">>> Evaluando...")
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"    AUC-ROC Score: {auc:.4f} (Métrica clave)")
    
    if not os.path.exists("../artifacts"):
        os.makedirs("../artifacts")
        
    joblib.dump(model, "../artifacts/modelo_rf.pkl")
    joblib.dump(X.columns.tolist(), "../artifacts/columnas_entrenamiento.pkl")
    
    print(">>> Modelo y columnas guardados en /artifacts")

if __name__ == "__main__":
    main()