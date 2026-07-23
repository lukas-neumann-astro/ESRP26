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
output_dir = 'toplines_training'
sources = ['W43', 'W49A', 'G45.1+0.1']
# target quantity is both 'log_N(H2)' and 'log_G0' simultaneously
target = ['log_N(H2)', 'log_G0']
top_lines = ['13CO10', 'CO10', 'C18O10', 'HCN10']

# --- network hyperparameters -------------------------------------------------
KERNELS = [(32, 10), (64, 8), (128, 5)]
HIDDEN_UNITS_CNN = [64, 128, 64, 32]
DROPOUT_RATE  = 0        # dropout fraction applied after each hidden layer
LEARNING_RATE = 1e-3        # initial Adam learning rate
BATCH_SIZE    = 256         # mini-batch size
MAX_EPOCHS    = 2000         # upper limit; EarlyStopping usually terminates earlier
PATIENCE      = 20          # EarlyStopping patience (epochs without val improvement)
TEST_SIZE     = 0.10        # fraction of data held out for testing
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

#create index mapping to top lines columns
line_col_indices = {}
for line in top_lines:
    idxs = [i for i, col in enumerate(line_cols)
            if col.endswith(f'SHUFF_{line}')]
    if idxs:                          # line present in the feature set
        line_col_indices[line] = idxs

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

    #load in the data into the array
    for k in range(num_samples):
        labels_2d[k + i * ROWS_PER_CLOUD, :] = [t[col][k] for col in target]
        for j, line in enumerate(line_cols):
            arr = t[line][k]
            features_2d[k + i * ROWS_PER_CLOUD,:,j] = arr
             


#mask out any nans
non_nan_mask = ~np.isnan(features_2d).any(axis = (1,2))
num_valid = np.sum(non_nan_mask)

y = labels_2d[non_nan_mask]
print(f'labels shape: {y.shape}')

X = features_2d[non_nan_mask]
print(f'features shape: {X.shape}')
    

# --- train / test split -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
)

print(f'Training samples: {len(X_train)}')
print(f'Test samples:     {len(X_test)}')
num_train = len(X_train)
num_test = len(X_test)

# --- min-max normalise each input feature across the training set ------------
# The scaler is fit ONLY on the training set to avoid data leakage.
#As Sklearn MinMaxScaler expects a 1d input for each sample, I first flatten the data then apply the scaling (each spaxel of each line treated independently)
X_train_flat = X_train.reshape(num_train, -1)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_train_scaled = X_train_scaled.reshape(num_train, num_spaxels, num_lines)

X_test_flat = X_test.reshape(num_test, -1)
X_test_scaled  = scaler.transform(X_test_flat)
X_test_scaled = X_test_scaled.reshape(num_test, num_spaxels, num_lines)

print(f'\nFeature range after scaling (train): '
      f'[{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]')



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


# -------------------------
# Train Models using only pre-specified top lines 
# -------------------------
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    min_delta=1e-6,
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

#save scaler (will not differ between models because each line is scaled separately)
import joblib
scaler_path = f'{output_dir}/toplines_CNN1d_scaler.joblib'
joblib.dump(scaler, scaler_path)
print(f'Scaler saved → {scaler_path}')

lines_idx_currently_in_use = [] #initialize as empty and add more as we loop over lines
for i, line in enumerate(top_lines):
    print('Trainiing with addition of line {line}')
    model = build_model_CNN1d(i+1, num_spaxels, KERNELS, HIDDEN_UNITS_CNN, DROPOUT_RATE, LEARNING_RATE)
    lines_idx_currently_in_use.append(line_col_indices[line])
    X_used = X_train_scaled[:,:,lines_idx_currently_in_use]
    history = model.fit(
        X_used, y_train,
        validation_split=0.10,       # 10 % of training data used as validation
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[early_stop, reduce_lr],
        verbose=1,)
    
    model_path  = f'{output_dir}/toplines_CNN1d_model_num{i+1}_{line}.keras'
    model.save(model_path)
    #predict and save plots
    y_pred_test = model.predict(X_test_scaled[:,:,lines_idx_currently_in_use], verbose=0)
    y_pred_test_H2 = y_pred_test[:,0]
    y_pred_test_G0 = y_pred_test[:,1]
    plot_scatter_and_residuals(y_test[:,0], y_pred_test_H2, label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', savepath=f'{output_dir}/toplines_H2_test_set_performance_num{i+1}_{line}.pdf')
    plot_scatter_and_residuals(y_test[:,1], y_pred_test_G0, label=r'G_0', unit=None, savepath=f'{output_dir}/toplines_G0_test_set_performance_num{i+1}_{line}.pdf')


