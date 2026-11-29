import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 1. Definirea numelor coloanelor
index_cols = ['unit_nr', 'time_cycles']
setting_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
sensor_cols = [f's_{i}' for i in range(1, 22)]
col_names = index_cols + setting_cols + sensor_cols

# 2. Încărcarea datelor
train_df = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=col_names)
test_df = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=col_names)
y_test_true = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])

# 3. Verificarea lungimii traiectoriilor run-to-failure
max_cycles = train_df.groupby('unit_nr')['time_cycles'].max()
print(f"Număr motoare train: {train_df['unit_nr'].nunique()}")
print(f"Durată viață (cicluri) -> Min: {max_cycles.min()}, Max: {max_cycles.max()}, Medie: {max_cycles.mean():.1f}")

# 4. Identificarea și eliminarea coloanelor constante (std < 0.01)
stats = train_df[setting_cols + sensor_cols].std()
constant_cols = stats[stats < 0.01].index.tolist()
print(f"Coloane constante eliminate ({len(constant_cols)}): {constant_cols}")

feature_cols = [c for c in (setting_cols + sensor_cols) if c not in constant_cols]
train_clean = train_df[index_cols + feature_cols].copy()
test_clean = test_df[index_cols + feature_cols].copy()

# 5. Construirea etichetei Piece-wise Linear RUL (plafonată la 125 cicluri)
R_MAX = 125
train_clean['max_cycle'] = train_clean.groupby('unit_nr')['time_cycles'].transform('max')
train_clean['RUL'] = (train_clean['max_cycle'] - train_clean['time_cycles']).clip(upper=R_MAX)
train_clean.drop(columns=['max_cycle'], inplace=True)

# 6. Normalizarea trăsăturilor (MinMaxScaler fit-uit DOAR pe train)
scaler = MinMaxScaler(feature_range=(-1, 1))
train_clean[feature_cols] = scaler.fit_transform(train_clean[feature_cols])
test_clean[feature_cols] = scaler.transform(test_clean[feature_cols])

# 7. Vizualizare rapidă pentru raport (distribuția vieții + evoluția unui senzor)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(max_cycles, bins=15, edgecolor='black', color='steelblue')
axes[0].set_title('Distribuția duratei de viață a motoarelor (FD001)')
axes[0].set_xlabel('Număr total de cicluri până la defectare')
axes[0].set_ylabel('Număr motoare')

for unit in [1, 2, 3]:
    sub = train_clean[train_clean['unit_nr'] == unit]
    axes[1].plot(sub['RUL'], sub['s_11'], label=f'Motor {unit}', alpha=0.8)
axes[1].invert_xaxis()  # RUL scade de la 125 spre 0
axes[1].set_title('Evoluția senzorului s_11 (normalizat) vs. RUL')
axes[1].set_xlabel('RUL (cicluri rămase)')
axes[1].set_ylabel('Valoare normalizată s_11')
axes[1].legend()

plt.tight_layout()
plt.savefig('eda_fd001.png', dpi=150)
plt.show()