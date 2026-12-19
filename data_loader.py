import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_cmapss(data_dir="data", window_size=30, r_max=125):
    index_cols = ['unit_nr', 'time_cycles']
    setting_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
    sensor_cols = [f's_{i}' for i in range(1, 22)]
    col_names = index_cols + setting_cols + sensor_cols

    # 1. Încărcarea fișierelor brute FD001
    train_df = pd.read_csv(f"{data_dir}/train_FD001.txt", sep=r"\s+", header=None, names=col_names)
    test_df = pd.read_csv(f"{data_dir}/test_FD001.txt", sep=r"\s+", header=None, names=col_names)
    y_test_raw = pd.read_csv(f"{data_dir}/RUL_FD001.txt", sep=r"\s+", header=None, names=['RUL'])

    # 2. Eliminarea coloanelor constante (păstrăm cei 14 senzori informativi)
    stds = train_df[setting_cols + sensor_cols].std()
    feature_cols = stds[stds >= 0.01].index.tolist()

    # 3. Calculul etichetei Piece-wise Linear RUL (plafonată la r_max = 125)
    max_cycles = train_df.groupby('unit_nr')['time_cycles'].transform('max')
    train_df['RUL'] = (max_cycles - train_df['time_cycles']).clip(upper=r_max)

    # 4. Împărțire la nivel de motor (80 train / 20 val) pentru a preveni data leakage
    train_units = np.arange(1, 81)
    val_units = np.arange(81, 101)

    # 5. Normalizare MinMax [-1, 1] calibrată EXCLUSIV pe motoarele de antrenare
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train_df[train_df['unit_nr'].isin(train_units)][feature_cols])

    train_df[feature_cols] = scaler.transform(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    # 6. Funcție auxiliară pentru decuparea ferestrelor glisante (N, W, F)
    def build_windows(df, units):
        X_list, y_list = [], []
        for u in units:
            sub = df[df['unit_nr'] == u]
            data_vals = sub[feature_cols].values
            rul_vals = sub['RUL'].values
            for i in range(window_size, len(sub) + 1):
                X_list.append(data_vals[i - window_size : i])
                y_list.append(rul_vals[i - 1])
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)

    X_train, y_train = build_windows(train_df, train_units)
    X_val, y_val = build_windows(train_df, val_units)

    # Pentru setul de test se extrage ultima fereastră (30 cicluri) a fiecărui motor
    X_test = np.array([
        test_df[test_df['unit_nr'] == u][feature_cols].values[-window_size:]
        for u in test_df['unit_nr'].unique()
    ], dtype=np.float32)
    y_test = y_test_raw['RUL'].values.clip(max=r_max).astype(np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test