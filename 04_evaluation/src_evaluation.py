import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

plt.style.use('ggplot')

def main():
    print(">>> 1. Cargando datos y modelo...")
    df = pd.read_parquet("../data/datos_procesados.parquet")
    
    model = joblib.load("../artifacts/modelo_rf.pkl")
    
    y = df['TARGET']
    X = df.drop(columns=['TARGET', 'SK_ID_CURR'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "="*40)
    print("REPORTE DE CLASIFICACIÓN")
    print("="*40)
    print(classification_report(y_test, y_pred))
    
    auc = roc_auc_score(y_test, y_prob)
    print(f"AUC-ROC SCORE: {auc:.4f}")
    print("(Este número ponlo en grande en tu PPT)")

    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Matriz de Confusión')
    plt.xlabel('Predicción')
    plt.ylabel('Realidad')
    plt.tight_layout()
    plt.savefig("matriz_confusion.png")
    print(">>> Gráfico guardado: matriz_confusion.png")

    plt.figure(figsize=(10, 8))
    importances = model.feature_importances_
    indices = importances.argsort()[::-1][:15] 
    
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
    plt.xlabel('Importancia Relativa')
    plt.title('Top 15 Variables más Importantes')
    plt.gca().invert_yaxis() 
    plt.tight_layout()
    plt.savefig("importancia_variables.png")
    print(">>> Gráfico guardado: importancia_variables.png")

if __name__ == "__main__":
    main()