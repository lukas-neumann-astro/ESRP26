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
import joblib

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
output_dir = 'cross_clouds_test'
sources = ['W43', 'W49A', 'G45.1+0.1']
# target quantity is both 'log_N(H2)' and 'log_G0' simultaneously
target = ['log_N(H2)', 'log_G0']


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
    X_flat = X.reshape(num_valid, -1) #to apply scaled

    

    #get baseline map prediction (all lines used)
    for source in sources:
        if source != sources[i]:
            #apply learned scaler (after first flattening data and then reshape)
            scaler_path = f'combined_CNN1d_scaler_{source}.joblib'
            scaler = joblib.load(scaler_path)
            X_scaled  = scaler.transform(X_flat)
            X_scaled = X_scaled.reshape(num_valid, num_spaxels, num_lines)
            #load in and apply model
            model_path = f'combined_CNN1d_model_{source}.keras'
            model = keras.models.load_model(model_path)
            y_pred = model.predict(X_scaled)
            y_pred_H2 = y_pred[:,0]
            y_pred_G0 = y_pred[:,1]
            #create plots
            plot_prediction_maps(t, y_H2, y_pred_H2, label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', cmap='bone_r', savepath=f'{output_dir}/H2_{source}_model_applied_to_{sources[i]}.pdf')
            plt.close()
            plot_scatter_and_residuals(y_H2, y_pred_H2, label=r'N_{\mathrm{H_2}}', unit=r'\mathrm{cm}^{-2}', savepath=f'{output_dir}/scatter_H2_{source}_model_applied_to_{sources[i]}.pdf')
            plt.close()
            plot_prediction_maps(t, y_G0, y_pred_G0, label=r'G_0', unit=None, cmap='afmhot', savepath=f'{output_dir}/G0_{source}_model_applied_to_{sources[i]}.pdf')
            plt.close()
            plot_scatter_and_residuals(y_G0, y_pred_G0, label=r'G_0', unit=None, savepath=f'{output_dir}/scatter_G0_{source}_model_applied_to_{sources[i]}.pdf')
            plt.close()

    
    

