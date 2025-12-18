import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


DATA_PATH = "../data/application_.parquet"

def main():
    print(">>> INICIANDO ANÁLISIS EXPLORATORIO DE DATOS (EDA) <<<")
    
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: No se encuentra el archivo en {DATA_PATH}")
        return

    df = pd.read_parquet(DATA_PATH)
    print(f"Dataset cargado. Dimensiones: {df.shape}")
    
    print("\n--- Primeras 5 filas ---")
    print(df.head())
    
    print("\n--- Tipos de datos ---")
    print(df.dtypes.value_counts())
    
    print("\n--- Distribución de la Variable Objetivo (TARGET) ---")
    target_counts = df['TARGET'].value_counts(normalize=True) * 100
    print(target_counts)
    
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df['TARGET'])
    plt.title('Desbalance de Clases (0: Paga, 1: No Paga)')
    plt.savefig("distribucion_target.png")
    print(">>> Gráfico guardado: distribucion_target.png")
    
    print("\n--- Top 10 Columnas con más datos vacíos ---")
    missing = df.isnull().mean() * 100
    print(missing.sort_values(ascending=False).head(10))
    
    print("\n>>> FIN DEL EDA. Reporte generado.")

if __name__ == "__main__":
    main()