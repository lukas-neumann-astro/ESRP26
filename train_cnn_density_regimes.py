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
utc_string = time.strftime("%Y_%m_%d_%H:%M", time.gmtime()) #get current time to ensure saved model has a unique name and does not overwrite other features
print(f'***\ntime / model name: {utc_string}\n***')



# --- user settings ---------------------------------------------------
data_dir = '/nfs/home/spetynia/work/hexmaps'  # path to the data directory (CHANGE TO YOUR OWN PATH)
output_dir = 'density_regimes'
sources = ['W43', 'W49A', 'G45.1+0.1']
# target quantity is both 'log_N(H2)' and 'log_G0' simultaneously
target = ['log_N(H2)', 'log_G0']

# --- network hyperparameters -------------------------------------------------
KERNELS = [(32, 10), (64, 8), (128, 5)]
HIDDEN_UNITS_CNN = [64, 128, 64, 32]
DROPOUT_RATE  = 0        # dropout fraction applied after each hidden layer
LEARNING_RATE = 1e-3        # initial Adam learning rate
BATCH_SIZE    = 256         # mini-batch size
MAX_EPOCHS    = 1200         # upper limit; EarlyStopping usually terminates earlier
PATIENCE      = 20          # EarlyStopping patience (epochs without val improvement)
TEST_SIZE     = 0.15        # fraction of data held out for testing
RANDOM_SEED   = 42
ROWS_PER_CLOUD = 7500       #initial assumption on the number of pixels in each cloud image - redundant rows will be removed so overestimate this ;)
# ----------------------------------------------------------------------------

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# --- load data ---------------------------------------------------
ecsv_files = []
for source in sources:
    ecsv_files.append(f'{data_dir}/{source}_hexmaps_60p0as_2026_07_08.ecsv')
feature_cols = get_shuff_spectral_features(target)
line_cols = feature_cols[1:]

num_samples = 0 #initiate as 0 and append as new files added
for i, ecsv_file in enumerate(ecsv_files):
    t = load_cloud(ecsv_file)
    # -------------------------
    # Process parameters
    # -------------------------
    num_samples = len(t)
    print(f'loaded cloud {sources[i]}')
    if i == 0:
        num_lines = len(line_cols)
        num_spaxels = len(t[line_cols[0]][0])
        features_2d = np.full(shape = (ROWS_PER_CLOUD * len(ecsv_files), num_spaxels, num_lines), fill_value=np.nan) #create a feature matrix for CNN 
        #this ordering is important for how Keras applied 1 dimensional convolution filters (see discussion later)
        #initiate as full array of nan and give plenty of space for all inputs - then redundant rows will be dropped
        #print(type(features_2d))
        labels_2d = np.full(shape = (ROWS_PER_CLOUD * len(ecsv_files), 2), fill_value=np.nan)
        av_value = np.full(ROWS_PER_CLOUD * len(ecsv_files), fill_value=np.nan) #get this for splitting the data into 4 categories (explained below)

    #load in the data into the array
    for k in range(num_samples):
        labels_2d[k + i * ROWS_PER_CLOUD, :] = [t[col][k] for col in target]
        av_value[k + i * ROWS_PER_CLOUD] = t['Av'][k]
        for j, line in enumerate(line_cols):
            arr = t[line][k]
            features_2d[k + i * ROWS_PER_CLOUD,:,j] = arr
             


#mask out any nans
non_nan_mask = ~np.isnan(features_2d).any(axis = (1,2))
num_valid = np.sum(non_nan_mask)

av_value = av_value[non_nan_mask]

y = labels_2d[non_nan_mask]
print(f'labels shape: {y.shape}')

X = features_2d[non_nan_mask]
print(f'features shape: {X.shape}')
    

# Here I don't do train-test split - the goal is not to test the validity of the resulting model but rather
# to see what lines become most influential depending on which density regime
# I follow the split from Gratier, 2021
# Diffuse gas: Av < 2
# Translucent gas: 2 <= Av < 6
# Filaments: 6 <= Av < 15
# Dense cores: 15 <= Av

diffuse_mask = (av_value < 2)
translucent_mask = ((2 <= av_value) & (av_value < 6))
filament_mask = ((6 <= av_value) & (av_value < 15))
dense_mask = (15 <= av_value)

X_diffuse = X[diffuse_mask]
y_diffuse = y[diffuse_mask]

X_translucent = X[translucent_mask]
y_translucent = y[translucent_mask]

X_filament = X[filament_mask]
y_filament = y[filament_mask]

X_dense = X[dense_mask]
y_dense = y[dense_mask]


# ---------------------
# Build Model
# ---------------------

def build_model_CNN1d(n_lines, n_spaxels, kernels, hidden_units, dropout_rate, learning_rate):
    """
    Construct and compile the fully connected 1-dimensional CNN for regression.
    Convolutional kernels are applied along the spaxels, enabling the network to learn how to extract most relevant spatial features of each line.

    Parameters
    ----------
    n_lines   : int   — number of input lines
    n_spaxels: int - number of spaxels for each line
    kernels: list - list of tuples of the form (number of kernels, kernel size)
    hidden_units  : list  — number of neurons in each hidden layer
    dropout_rate  : float — Dropout fraction (same for all layers)
    learning_rate : float — initial Adam learning rate

    Returns
    -------
    keras.Model (compiled)
    """
    model = keras.Sequential(name='LEGO_ANN')

    # --- input ---
    model.add(keras.Input(shape=(n_spaxels, n_lines), name='input'))

    # --- convolution layers ---
    for i, tup in enumerate(kernels):
        num_filters, len_kernel = tup #unpack tuple
        model.add(layers.Conv1D(filters = num_filters, kernel_size = len_kernel, padding = 'same', activation = 'relu', name = f'convolution_{i+1}'))


    #model.add(layers.GlobalMaxPooling1D())
    model.add(layers.Flatten())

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

# Training callbacks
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


for X_train, y_train, gas_type in zip([X_diffuse, X_translucent, X_filament, X_dense],
                                          [y_diffuse, y_translucent, y_filament, y_dense],
                                          ['diffuse', 'translucent', 'filament', 'dense']):
    model = build_model_CNN1d(num_lines, num_spaxels, KERNELS, HIDDEN_UNITS_CNN, DROPOUT_RATE, LEARNING_RATE)
    model.summary()

    # -------------------------
    # Train Model 
    # -------------------------

    # --- min-max normalise each input feature across the training set ------------
    # The scaler is fit ONLY on the training set to avoid data leakage.
    #As Sklearn MinMaxScaler expects a 1d input for each sample, I first flatten the data then apply the scaling (each spaxel of each line treated independently)
    num_train = len(X_train)
    X_train_flat = X_train.reshape(num_train, -1)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_train_scaled = X_train_scaled.reshape(num_train, num_spaxels, num_lines)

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
    # Save model for future testing
    # -------------------------------
    import joblib

    model_path  = f'{output_dir}/combined_CNN1d_model_{gas_type}.keras'
    scaler_path = f'{output_dir}/combined_CNN1d_scaler_{gas_type}.joblib'

    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    print(f'Model saved  → {model_path}')
    print(f'Scaler saved → {scaler_path}')

    # --- to reload later: ---
    # from tensorflow import keras
    # import joblib
    # model  = keras.models.load_model(model_path)
    # scaler = joblib.load(scaler_path)


    # ----------------------------------
    # Ablation test (line importance)
    # ----------------------------------

    from lego_utils import DEFAULT_LINES, DEFAULT_MOMENTS
    y_pred_train = model.predict(X_train_scaled, verbose = 0)
    baseline_mae = mean_absolute_error(y_train, y_pred_train)
    print(f'Baseline MAE: {baseline_mae:.4f} dex')
    baseline_mae_H2 = mean_absolute_error(y_train[:,0], y_pred_train[:,0])
    baseline_mae_G0 = mean_absolute_error(y_train[:,1], y_pred_train[:,1])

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
        X_ablated = X_train.copy()         # work in unscaled space
        X_ablated[:, :, idxs] = 0.0         # zero out spectra of this line
        #X_train_flat = X_train.reshape(num_train, -1)
        #scaler = MinMaxScaler()
        #X_train_scaled = scaler.fit_transform(X_train_flat)
        #X_train_scaled = X_train_scaled.reshape(num_train, num_spaxels, num_lines)
        X_ablated = X_ablated.reshape(num_train, -1)
        X_ablated_scaled = scaler.transform(X_ablated)
        X_ablated_scaled = X_ablated_scaled.reshape(num_train, num_spaxels, num_lines)
        y_ablated = model.predict(X_ablated_scaled, verbose=0)
        delta_mae[line] = mean_absolute_error(y_train, y_ablated) - baseline_mae
        delta_mae_H2[line] = mean_absolute_error(y_train[:,0], y_ablated[:,0]) - baseline_mae_H2
        delta_mae_G0[line] = mean_absolute_error(y_train[:,1], y_ablated[:,1]) - baseline_mae_G0

    # sort by importance (largest ΔMAE first)
    sorted_lines  = sorted(delta_mae, key=delta_mae.get, reverse=True)
    sorted_deltas = [delta_mae[l] for l in sorted_lines]

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ['tab:red' if d > 0.005 else 'tab:blue' for d in sorted_deltas]
    ax.barh(sorted_lines, sorted_deltas, color=colors)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel(r'$\Delta$ MAE when line is zeroed out (dex)')
    ax.set_title(f'combined - per-line contribution to {gas_type} gas prediction')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f'{output_dir}/ablation_{gas_type}.pdf')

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
    ax.set_title(f'H2 — per-line contribution to {gas_type} gas prediction')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f'{output_dir}/ablation_H2_{gas_type}.pdf')

    #G0
    sorted_lines  = sorted(delta_mae_G0, key=delta_mae_G0.get, reverse=True)
    sorted_deltas = [delta_mae_G0[l] for l in sorted_lines]

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ['tab:red' if d > 0.005 else 'tab:blue' for d in sorted_deltas]
    ax.barh(sorted_lines, sorted_deltas, color=colors)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel(r'$\Delta$ MAE for H2 when line is zeroed out (dex)')
    ax.set_title(f'G0 — per-line contribution to {gas_type} prediction')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f'{output_dir}/ablation_G0_{gas_type}.pdf')
    
print(f'Pixels of diffuse gas: {len(X_diffuse)}')
print(f'Pixels of translucent gas: {len(X_translucent)}')
print(f'Pixels of filaments: {len(X_filament)}')
print(f'Pixels of dense cores: {len(X_dense)}')