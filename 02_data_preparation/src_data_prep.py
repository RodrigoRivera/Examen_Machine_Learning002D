import pandas as pd
import numpy as np
import os


PATH_DATA = "../data"
PATH_OUTPUT = "../data"

def main():
    print(">>> 1. Cargando datos...")
    df_main = pd.read_parquet(os.path.join(PATH_DATA, "application_.parquet"))
    df_bureau = pd.read_parquet(os.path.join(PATH_DATA, "bureau.parquet"))
    
    print(f"    Filas Main: {df_main.shape[0]}")
    print(f"    Filas Bureau: {df_bureau.shape[0]}")

    print(">>> 2. Generando agregaciones de Bureau (Historial crediticio)...")
    
    bureau_agg = df_bureau.groupby('SK_ID_CURR').agg({
        'DAYS_CREDIT': ['mean', 'max', 'min'],     
        'AMT_CREDIT_SUM': ['mean', 'max', 'sum'],  
        'AMT_CREDIT_SUM_DEBT': ['mean', 'sum']    
    })
    
    bureau_agg.columns = pd.Index(['BUREAU_' + e[0] + "_" + e[1].upper() for e in bureau_agg.columns.tolist()])
    
    print(">>> 3. Uniendo tablas (Merge)...")
    df_final = df_main.merge(bureau_agg, on='SK_ID_CURR', how='left')
    
    new_cols = bureau_agg.columns
    df_final[new_cols] = df_final[new_cols].fillna(0)
    
    print(">>> 4. Preprocesamiento final...")

    df_final = pd.get_dummies(df_final, drop_first=True)
    
    df_final = df_final.rename(columns = lambda x:re.sub('[^A-Za-z0-9_]+', '', x))

    df_final = df_final.fillna(0)
    
    output_file = os.path.join(PATH_OUTPUT, "datos_procesados.parquet")
    df_final.to_parquet(output_file)
    print(f">>> ¡ÉXITO! Archivo guardado en: {output_file}")
    print(f"    Dimensiones finales: {df_final.shape}")

import re
if __name__ == "__main__":
    main()