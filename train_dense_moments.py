#----------------------------
# Imports                   
#----------------------------

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

# Astropy / LEGO utilities
from lego_utils import load_cloud, get_feature_columns, plot_scatter_and_residuals, plot_prediction_maps, get_spectral_features, get_shuff_spectral_features

# Scikit-learn preprocessing and evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

print(f'TensorFlow version: {tf.__version__}')
print(f'Keras version:      {keras.__version__}')
import time
utc_string = 'G45.1+0.1'#time.strftime("%Y_%m_%d_%H:%M", time.gmtime()) #get current time to ensure saved model has a unique name and does not overwrite other features
print(f'***\ntime / model name: {utc_string}\n***')



# --- user settings ---------------------------------------------------
source = 'G45.1+0.1'                                    # name of the cloud
multiple_clouds = False
data_dir = '/nfs/home/spetynia/work/hexmaps'  # path to the data directory (CHANGE TO YOUR OWN PATH)
ecsv_file = f'{data_dir}/{source}_hexmaps_60p0as_2026_07_08_2D.ecsv'   # path to the PyStructure table

# target quantity to predict ('log_N(H2)' or 'log_G0')
target = ['log_N(H2)', 'log_G0']

# axis labels used for plots, set automatically
label, unit, cmap = {
    'log_N(H2)': (r'N_{\mathrm{H_2}}', r'\mathrm{cm}^{-2}', 'bone_r'),
    'log_G0':    (r'G_0',                None,                  'afmhot'),
}[target[0]]

# --- network hyperparameters -------------------------------------------------
HIDDEN_UNITS  = [64, 128, 64, 32]   # neurons in the two hidden layers (Bracci+25 style)
DROPOUT_RATE  = 0.0        # dropout fraction applied after each hidden layer
LEARNING_RATE = 1e-3        # initial Adam learning rate
BATCH_SIZE    = 256         # mini-batch size
MAX_EPOCHS    = 2000         # upper limit; EarlyStopping usually terminates earlier
PATIENCE      = 20          # EarlyStopping patience (epochs without val improvement)
TEST_SIZE     = 0.15        # fraction of data held out for testing
RANDOM_SEED   = 42
# ----------------------------------------------------------------------------

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# --- load data ---------------------------------------------------
t = load_cloud(ecsv_file)
print(f'Source: {source}  |  {len(t)} sampling points')


if multiple_clouds:
    source = 'W43'                                    # name of the cloud
    ecsv_file = f'{data_dir}/{source}_hexmaps_60p0as_2026_07_08_2D.ecsv'   # path to the PyStructure table
    t2 = load_cloud(ecsv_file)
    source = 'G45.1+0.1'
    ecsv_file = f'{data_dir}/{source}_hexmaps_60p0as_2026_07_08_2D.ecsv'   # path to the PyStructure table
    t3 = load_cloud(ecsv_file)
    source = 'combined'

feature_cols = get_feature_columns(target)
# feature_cols[0] is the target; the rest are the molecular line columns
line_cols = feature_cols[1:]
feature_cols[0] = 'log_N(H2)'
feature_cols.insert(1,'log_G0')

# convert to pandas for easy NaN handling
df = t[feature_cols].to_pandas()
if multiple_clouds:
    df2 = t2[feature_cols].to_pandas()
    df3 = t3[feature_cols].to_pandas()
    df = pd.concat([df, df2, df3])

# drop rows with any NaN in features or target
df_clean = df.dropna()
print(f'Rows before NaN removal: {len(df)}')
print(f'Rows after  NaN removal: {len(df_clean)}')

X = df_clean[line_cols].values.astype(np.float32)
y = df_clean[target].values.astype(np.float32)

# also keep the index to reconstruct the spatial map later
clean_idx = df_clean.index.values
print(f'\nFeature matrix shape: {X.shape}  (n_samples × n_features)')
print(f'Target vector shape:  {y.shape}')
    

# --- train / test split -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
)

print(f'Training samples: {len(X_train)}')
print(f'Test samples:     {len(X_test)}')

# --- min-max normalise each input feature across the training set ------------
# The scaler is fit ONLY on the training set to avoid data leakage.
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f'\nFeature range after scaling (train): '
      f'[{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]')


# ---------------------
# Build Model
# ---------------------

n_features = X_train_scaled.shape[1]

def build_model(n_features, hidden_units, dropout_rate, learning_rate):
    """
    Construct and compile the fully connected ANN for regression.

    Parameters
    ----------
    n_features    : int   — number of input features
    hidden_units  : list  — number of neurons in each hidden layer
    dropout_rate  : float — Dropout fraction (same for all layers)
    learning_rate : float — initial Adam learning rate

    Returns
    -------
    keras.Model (compiled)
    """
    model = keras.Sequential(name='LEGO_ANN')

    # --- input ---
    model.add(keras.Input(shape=(n_features,), name='input'))

    # --- hidden layers (Bracci et al. 2025 architecture) ---
    for i, units in enumerate(hidden_units):
        model.add(layers.Dense(units, activation='relu', name=f'dense_{i+1}'))
        #model.add(layers.Dropout(dropout_rate, name=f'dropout_{i+1}'))

    # --- output (single continuous value) ---
    model.add(layers.Dense(2, activation='linear', name='output'))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae'],
    )
    return model

model = build_model(n_features, HIDDEN_UNITS, DROPOUT_RATE, LEARNING_RATE)
model.summary()

# -------------------------
# Train Model 
# -------------------------
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    min_delta=5e-6,
    patience=PATIENCE,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=1e-7,
    verbose=1,
)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.1,       # 10 % of training data used as validation
    batch_size=BATCH_SIZE,
    epochs=MAX_EPOCHS,
    callbacks=[early_stop, reduce_lr],
    verbose=1,
)

print(f'\nTraining stopped at epoch {len(history.history["loss"])}'
      f'  (best val_loss = {min(history.history["val_loss"]):.4f})')


# -------------------------------
# Test set predictions + plots
# -------------------------------

y_pred_test = model.predict(X_test_scaled, verbose=0)
y_pred_test_H2 = y_pred_test[:,0]
y_pred_test_G0 = y_pred_test[:,1]

# regression metrics - H2
print('Predicitng Log_N(H2)')
mae  = mean_absolute_error(y_test[:,0], y_pred_test_H2)
r2   = r2_score(y_test[:,0], y_pred_test_H2)
bias = np.mean(y_pred_test_H2 - y_test[:,0])

print(f'Test set performance ({len(y_test)} points)')
print(f'  MAE  = {mae:.3f} dex')
print(f'  R²   = {r2:.3f}')
print(f'  Bias = {bias:.3f} dex')

plot_scatter_and_residuals(y_test[:,0], y_pred_test_H2, label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', savepath=f'H2_test_set_performance_{utc_string}_2D.pdf')

# regression metrics - G0
print('Predicitng Log_G0')
mae  = mean_absolute_error(y_test[:,1], y_pred_test_G0)
r2   = r2_score(y_test[:,1], y_pred_test_G0)
bias = np.mean(y_pred_test_G0 - y_test[:,1])

print(f'Test set performance ({len(y_test)} points)')
print(f'  MAE  = {mae:.3f} dex')
print(f'  R²   = {r2:.3f}')
print(f'  Bias = {bias:.3f} dex')

plot_scatter_and_residuals(y_test[:,1], y_pred_test_G0, label=r'G_0', unit=None, savepath=f'G0_test_set_performance_{utc_string}_2D.pdf')



# -------------------------------
# Save model for future testing
# -------------------------------
import joblib

model_path  = f'combined_CNN1d_model_{utc_string}_2D.keras'
scaler_path = f'combined_CNN1d_scaler_{utc_string}_2D.joblib'

model.save(model_path)
joblib.dump(scaler, scaler_path)
print(f'Model saved  → {model_path}')
print(f'Scaler saved → {scaler_path}')

# --- to reload later: ---
# from tensorflow import keras
# import joblib
# model  = keras.models.load_model(model_path)
# scaler = joblib.load(scaler_path)



"""
# ----------------------------------
# Ablation test (line importance)
# ----------------------------------

from lego_utils import DEFAULT_LINES, DEFAULT_MOMENTS

baseline_mae = mean_absolute_error(y_test, y_pred_test)
print(f'Baseline MAE: {baseline_mae:.4f} dex')
print()
baseline_mae_H2 = mean_absolute_error(y_test[:,0], y_pred_test[:,0])
baseline_mae_G0 = mean_absolute_error(y_test[:,1], y_pred_test[:,1])

# Build a mapping from line name → column indices in X_test (unscaled)
line_col_indices = {}
for line in DEFAULT_LINES:
    idxs = [i for i, col in enumerate(line_cols)
            if col.endswith(f'SHUFF_{line}')]
    if idxs:                          # line present in the feature set
        line_col_indices[line] = idxs

delta_mae = {}
delta_mae_H2 = {}
delta_mae_G0 = {}
for line, idxs in line_col_indices.items():
    X_ablated = X_test.copy()         # work in unscaled space
    X_ablated[:, :, idxs] = 0.0         # zero out spectra of this line
    #X_train_flat = X_train.reshape(num_train, -1)
    #scaler = MinMaxScaler()
    #X_train_scaled = scaler.fit_transform(X_train_flat)
    #X_train_scaled = X_train_scaled.reshape(num_train, num_spaxels, num_lines)
    X_ablated = X_ablated.reshape(num_test, -1)
    X_ablated_scaled = scaler.transform(X_ablated)
    X_ablated_scaled = X_ablated_scaled.reshape(num_test, num_spaxels, num_lines)
    y_ablated = model.predict(X_ablated_scaled, verbose=0)
    delta_mae[line] = mean_absolute_error(y_test, y_ablated) - baseline_mae
    delta_mae_H2[line] = mean_absolute_error(y_test[:,0], y_ablated[:,0]) - baseline_mae_H2
    delta_mae_G0[line] = mean_absolute_error(y_test[:,1], y_ablated[:,1]) - baseline_mae_G0

# sort by importance (largest ΔMAE first)
sorted_lines  = sorted(delta_mae, key=delta_mae.get, reverse=True)
sorted_deltas = [delta_mae[l] for l in sorted_lines]

fig, ax = plt.subplots(figsize=(8, 7))
colors = ['tab:red' if d > 0.005 else 'tab:blue' for d in sorted_deltas]
ax.barh(sorted_lines, sorted_deltas, color=colors)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel(r'$\Delta$ MAE when line is zeroed out (dex)')
ax.set_title(f'combined - per-line contribution to {target} prediction (ANN)')
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(f'ablation_{utc_string}_2D.pdf')

# also print the top contributors
print(f'Top 5 most important lines:')
for line in sorted_lines[:5]:
    print(f'  {line:15s}  ΔMAE = {delta_mae[line]:+.4f} dex')

#create the plot for individual H2 and G0 prediction as well
#H2
sorted_lines  = sorted(delta_mae_H2, key=delta_mae_H2.get, reverse=True)
sorted_deltas = [delta_mae_H2[l] for l in sorted_lines]

fig, ax = plt.subplots(figsize=(8, 7))
colors = ['tab:red' if d > 0.005 else 'tab:blue' for d in sorted_deltas]
ax.barh(sorted_lines, sorted_deltas, color=colors)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel(r'$\Delta$ MAE for H2 when line is zeroed out (dex)')
ax.set_title(f'combined — per-line contribution to {target} prediction (ANN)')
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(f'ablation_H2_{utc_string}_2D.pdf')

#G0
sorted_lines  = sorted(delta_mae_G0, key=delta_mae_G0.get, reverse=True)
sorted_deltas = [delta_mae_G0[l] for l in sorted_lines]

fig, ax = plt.subplots(figsize=(8, 7))
colors = ['tab:red' if d > 0.005 else 'tab:blue' for d in sorted_deltas]
ax.barh(sorted_lines, sorted_deltas, color=colors)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel(r'$\Delta$ MAE for H2 when line is zeroed out (dex)')
ax.set_title(f'combined — per-line contribution to {target} prediction (ANN)')
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(f'ablation_G0_{utc_string}_2D.pdf')

"""