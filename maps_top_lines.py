#----------------------------
# Imports                   
#----------------------------

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd

# Astropy / LEGO utilities
from lego_utils import load_cloud, get_feature_columns, plot_scatter_and_residuals, plot_prediction_maps, get_spectral_features, get_shuff_spectral_features, DEFAULT_LINES, DEFAULT_MOMENTS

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
#print(f'***\ntime / model name: {utc_string}\n***')



# --- user settings ---------------------------------------------------
data_dir = '/nfs/home/spetynia/work/hexmaps'  # path to the data directory (CHANGE TO YOUR OWN PATH)
models_dir = 'toplines_training'
output_dir = 'toplines_training'
sources = ['W43', 'W49A', 'G45.1+0.1']
# target quantity is both 'log_N(H2)' and 'log_G0' simultaneously
target = ['log_N(H2)', 'log_G0']

baseline_model = keras.models.load_model(f'combined_CNN1d_model_combined.keras')
top_lines = ['13CO10', 'CO10', 'C18O10', 'HCN10'] #load in these models for comparison
print('Baseline:')
print(baseline_model.summary())
print(f'Input Shape: {baseline_model.input_shape}')

#reload
import joblib
baseline_scaler = joblib.load('combined_CNN1d_scaler_combined.joblib')
scaler = joblib.load(f'{models_dir}/toplines_CNN1d_scaler.joblib')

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
    fig_H2, ax_H2 = plt.subplots(nrows = len(top_lines) + 1, ncols = 3, figsize = (14, 5.5 * (len(top_lines) + 1)), layout = 'tight')
    fig_G0, ax_G0 = plt.subplots(nrows = len(top_lines) + 1, ncols = 3, figsize = (14, 5.5 * (len(top_lines) + 1)), layout = 'tight')
    t = load_cloud(ecsv_file)
    # -------------------------
    # Process parameters
    # -------------------------
    num_samples = len(t)
    print(f'loaded cloud {sources[i]}')
    num_lines = len(line_cols)
    num_spaxels = len(t[line_cols[0]][0])
    features_2d = np.full(shape = (num_samples, num_spaxels, num_lines), fill_value=np.nan) #create a feature matrix for CNN 
    #this ordering is important for how Keras applied 1 dimensional convolution filters (see discussion later)
    #initiate as full array of nan and give plenty of space for all inputs - then redundant rows will be dropped
    #print(type(features_2d))
    labels_2d = np.full(shape = (num_samples, 2), fill_value=np.nan)

    #load in the data into the array
    for k in range(num_samples):
        labels_2d[k, :] = [t[col][k] for col in target]
        for j, line in enumerate(line_cols):
            arr = t[line][k]
            features_2d[k,:,j] = arr
             
    #mask out any nans
    non_nan_mask = ~np.isnan(features_2d).any(axis = (1,2))
    num_valid = np.sum(non_nan_mask)

    y = labels_2d#[non_nan_mask]
    print(f'labels shape: {y.shape}')
    y_H2 = y[:,0]
    y_G0 = y[:,1]

    X = features_2d#[non_nan_mask]
    print(f'features shape: {X.shape}')
    num_valid = X.shape[0]

    #apply learned scaler (after first flattening data and then reshape)
    X_flat = X.reshape(num_valid, -1)
    X_scaled  = scaler.transform(X_flat)
    X_baseline_scaled = baseline_scaler.transform(X_flat)
    X_scaled = X_scaled.reshape(num_valid, num_spaxels, num_lines)
    X_baseline_scaled = X_baseline_scaled.reshape(num_valid, num_spaxels, num_lines)

    #get baseline map prediction (all lines used)
    y_pred = baseline_model.predict(X_baseline_scaled)
    y_pred_H2 = y_pred[:,0]
    y_pred_G0 = y_pred[:,1]
    plot_prediction_maps(t, y_H2, y_pred_H2, label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', cmap='bone_r', axs = ax_H2[-1,:])
    plot_prediction_maps(t, y_G0, y_pred_G0, label=r'G_0', unit=None, cmap='afmhot', axs = ax_G0[-1,:])
    ax_H2[-1,2].set_ylabel("All Lines", rotation=-90, labelpad=20)
    ax_H2[-1,2].yaxis.set_label_position("right")
    ax_G0[-1,2].set_ylabel("All Lines", rotation=-90, labelpad=20)
    ax_G0[-1,2].yaxis.set_label_position("right")

    #ablation test - zero out top lines and generate the plots
    # Build a mapping from line name → column indices in X_test (unscaled)

    idxs_lines_currently_used = [] #initiate as empty list and gradually append
    for line, idxs in line_col_indices.items():
        idxs_lines_currently_used.append(idxs)
        j = len(idxs_lines_currently_used)
        model_path = f'{models_dir}/toplines_CNN1d_model_num{j}_{line}.keras'
        model = keras.models.load_model(model_path)
        print(f'+ line: {line}')
        print(f'Input Shape: {model.input_shape}')
        y_pred = model.predict(X_scaled[:,:,idxs_lines_currently_used], verbose=0)

        plot_prediction_maps(t, y_H2, y_pred[:,0], label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', cmap='bone_r', axs = ax_H2[j-1,:])
        plot_prediction_maps(t, y_G0, y_pred[:,1], label=r'G_0', unit=None, cmap='afmhot', axs = ax_G0[j-1,:])
        ax_H2[j-1,2].set_ylabel(f"+ {line}", rotation=-90, labelpad=20)
        ax_H2[j-1,2].yaxis.set_label_position("right")
        ax_G0[j-1,2].set_ylabel(f"+ {line}", rotation=-90, labelpad=20)
        ax_G0[j-1,2].yaxis.set_label_position("right")
    
    fig_H2.savefig(f'{output_dir}/H2_top_lines_residuals_{sources[i]}.pdf')
    fig_G0.savefig(f'{output_dir}/G0_top_lines_residuals_{sources[i]}.pdf')
    plt.close()

