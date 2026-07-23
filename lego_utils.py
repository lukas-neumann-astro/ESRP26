"""
lego_utils.py
=============

Small helper module shared by the two example notebooks:

    01_data_exploration.ipynb
    02_random_forest_regression.ipynb

It collects the data-loading and plotting code that both notebooks need,
so that the notebooks themselves can stay short and focused on the
analysis steps.

Contents
--------
- ``load_cloud``             : read a PyStructure ``.ecsv`` table and add
                               dust-based physical quantities
- ``get_feature_columns``    : build the list of molecular-line columns
                               used as input features for the regression
- ``plot_map``               : quick-look map of any column vs. sky position
- ``plot_scatter_and_residuals`` : true-vs-predicted scatter + residual
                               histogram for a trained regression model
- ``plot_prediction_maps``   : side-by-side maps of true data, model
                               prediction, and residuals

References
----------
- Gas-to-dust conversion        : Kauffmann et al. (2008)
- N(H2)-to-Av conversion         : Bohlin et al. (1978); Kalberla et al. (2005)
- G0 from dust temperature        : Hollenbach et al. (1991)
- Random forest regression setup : Gratier et al. (2021)
"""

import numpy as np
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from scipy.stats import norm


# ----------------------------------------------------------------------
# physical conversion factors
# ----------------------------------------------------------------------

#: dust-based gas surface density -> H2 column density (Kauffmann et al. 2008)
SDGAS_TO_NH2 = 2.13e23 / u.g

#: H2 column density -> visual extinction (Bohlin et al. 1978; Kalberla et al. 2005)
AV_TO_NH2 = 1.8e21 * u.cm**-2 / u.mag

#: reference dust temperature used to estimate the radiation field strength
#: G0 = (Tdust / TDUST_REF)^5 (Hollenbach et al. 1991)
TDUST_REF = 12.2 * u.K


# ----------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------

def load_cloud(ecsv_file):
    """
    Load a PyStructure 2D ``.ecsv`` table and add dust-based physical
    quantities that are used throughout both notebooks.

    The PyStructure database stores the dust-based gas surface density
    (``MAP_SIGMAGAS``) and dust temperature (``MAP_TDUST``) derived from
    far-infrared/submm SED fitting. This function converts these into the
    quantities commonly used for the regression:

    - ``N(H2)``, ``log_N(H2)``   : H2 column density [cm^-2]
    - ``Av``                     : visual extinction [mag]
    - ``Tdust``, ``log_Tdust``   : dust temperature [K]
    - ``G0``, ``log_G0``         : interstellar radiation field strength

    Parameters
    ----------
    ecsv_file : str
        Path to the PyStructure ``..._data_struct_*_2D.ecsv`` file.

    Returns
    -------
    astropy.table.Table
        The input table with the additional dust-property columns.
    """
    t = Table.read(ecsv_file)

    # --- H2 column density from the dust-based gas surface density -----
    t['N(H2)'] = t['MAP_SIGMAGAS'] * SDGAS_TO_NH2
    t['e_N(H2)'] = t['EMAP_SIGMAGAS'] * SDGAS_TO_NH2
    t['log_N(H2)'] = np.log10(t['N(H2)'].value)

    # --- visual extinction (same conversion as Gratier et al. 2021) ----
    t['Av'] = t['N(H2)'] / AV_TO_NH2
    t['e_Av'] = t['e_N(H2)'] / AV_TO_NH2

    # --- dust temperature -----------------------------------------------
    t['Tdust'] = t['MAP_TDUST']
    t['e_Tdust'] = t['EMAP_TDUST']
    t['log_Tdust'] = np.log10(t['Tdust'].value)

    # --- interstellar radiation field strength --------------------------
    t['G0'] = (t['Tdust'] / TDUST_REF) ** 5
    t['log_G0'] = np.log10(t['G0'].value)

    return t


# ----------------------------------------------------------------------
# feature selection
# ----------------------------------------------------------------------

#: Molecular lines available in LEGO (3 mm window of the ORION-B line
#: survey). C17O is excluded because of known data artefacts.
DEFAULT_LINES = [
    'CO10', '13CO10', 'C18O10', 'HCOP10', 'HNC10', 'CS21', 'HCN10',
    'N2HP10', 'CN10', 'CCH10', 'H13CN10', 'H13COP10', 'HN13C10', 'H41A',
    'C34S21', 'CH3OH21', 'HC3N1211', 'HC5N3534', 'HC5N3635', 'HNCO43',
    'HNCO54', 'OCS98', 'SIO21', 'SO21',
]

#: Spectral moments used as regression features.
#: TPEAK = peak intensity, MOM0 = integrated intensity.
DEFAULT_MOMENTS = ['TPEAK', 'MOM0']


def get_feature_columns(target, lines=None, moments=None):
    """
    Build the list of table columns to use for the random forest
    regression: the ``target`` column followed by the requested
    line/moment combinations (e.g. ``TPEAK_CO10``, ``MOM0_CO10``, ...).

    Parameters
    ----------
    target : str
        Name of the column to be predicted (e.g. ``'log_N(H2)'`` or
        ``'log_G0'``). It is placed first in the returned list so it can
        easily be used as the ``target`` argument of ``pycaret.setup``.
    lines : list of str, optional
        Molecular line names. Defaults to ``DEFAULT_LINES``.
    moments : list of str, optional
        Spectral moments. Defaults to ``DEFAULT_MOMENTS``.

    Returns
    -------
    list of str
    """
    lines = DEFAULT_LINES if lines is None else lines
    moments = DEFAULT_MOMENTS if moments is None else moments

    columns = [target]
    for line in lines:
        for mom in moments:
            columns.append(f'{mom}_{line}')
    return columns


def get_spectral_features(target, lines=None):
    """Build the list of table columns to use for the neural network
    regression: the ``target`` column followed by the requested
    line spectral window (e.g. SPEC_CO10)

    Parameters
    ----------
    target : str
        Name of the column to be predicted (e.g. ``'log_N(H2)'`` or
        ``'log_G0'``). It is placed first in the returned list so it can
        easily be used as the ``target`` argument of ``pycaret.setup``.
    lines : list of str, optional
        Molecular line names. Defaults to ``DEFAULT_LINES``.

    Returns
    -------
    list of str"""

    lines = DEFAULT_LINES if lines is None else lines

    columns = [target]
    for line in lines:
            columns.append(f'SPEC_{line}')
    return columns


def get_shuff_spectral_features(target, lines=None):
    """Build the list of table columns to use for the neural network
    regression: the ``target`` column followed by the requested
    line spectral window (e.g. SPEC_CO10) - this function retrieves 
    spectra that are shuffled so that the central line peak is at 0 km/s

    Parameters
    ----------
    target : str
        Name of the column to be predicted (e.g. ``'log_N(H2)'`` or
        ``'log_G0'``). It is placed first in the returned list so it can
        easily be used as the ``target`` argument of ``pycaret.setup``.
    lines : list of str, optional
        Molecular line names. Defaults to ``DEFAULT_LINES``.

    Returns
    -------
    list of str"""

    lines = DEFAULT_LINES if lines is None else lines

    columns = [target]
    for line in lines:
            columns.append(f'SPEC_SHUFF_{line}')
    return columns

# ----------------------------------------------------------------------
# plotting
# ----------------------------------------------------------------------

def plot_map(table, column, label=None, cmap='viridis', ax=None,
              hex_size=15, vmin=None, vmax=None, show_av_contours=True):
    """
    Quick-look map of ``table[column]`` versus sky position (RA/Dec).

    Parameters
    ----------
    table : astropy.table.Table
        Table containing ``ra_deg``, ``dec_deg`` and ``column``.
    column : str
        Name of the column to plot.
    label : str, optional
        Colorbar label. Defaults to ``column``.
    cmap : str
        Matplotlib colormap name.
    ax : matplotlib.axes.Axes, optional
        Axes to plot into. A new figure is created if not given.
    hex_size : float
        Marker size for the hexagonal pixels.
    vmin, vmax : float, optional
        Colour scale limits.
    show_av_contours : bool
        If True, overplot contours of visual extinction at
        Av = 2, 6, 15 mag (traces dense gas; requires ``N(H2)`` column).

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    im = ax.scatter(table['RA'], table['DEC'], c=table[column],
                     cmap=cmap, marker='h', s=hex_size, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=label if label is not None else column)

    if show_av_contours and 'N(H2)' in table.colnames:
        contour_levels = np.array([2, 6, 15]) * AV_TO_NH2.value
        ax.tricontour(table['RA'], table['DEC'], table['N(H2)'],
                       levels=contour_levels, colors='k', linewidths=0.5)

    ax.set_xlabel('Right ascension (deg)')
    ax.set_ylabel('Declination (deg)')
    ax.invert_xaxis()
    ax.axis('equal')
    return ax


def plot_scatter_and_residuals(y_true, y_pred, label='y', unit=None,
                                 show_avg_trend=True, savepath=None):
    """
    Diagnostic plot for a regression model: true vs. predicted values
    (left) and a histogram of the residuals with a Gaussian fit (right).

    Parameters
    ----------
    y_true, y_pred : array-like
        True and predicted values (assumed to be in log10 scale).
    label : str
        LaTeX symbol of the quantity, e.g. ``r'N_\\mathrm{H_2}'``.
    unit : str, optional
        LaTeX unit, e.g. ``r'\\mathrm{cm}^{-2}'``. If given, axis labels
        are written as log10(quantity / unit).
    show_avg_trend : bool
        If True, overplot the median predicted value (and 16th-84th
        percentile range) in bins of the true value.
    savepath : str, optional
        If given, the figure is saved to this path.
    """
    x, y = np.asarray(y_true), np.asarray(y_pred)
    residuals = y - x

    # axis range
    xrange = np.nanmax(x) - np.nanmin(x)
    lo, hi = np.nanmin(x) - 0.1 * xrange, np.nanmax(x) + 0.1 * xrange

    # axis labels
    if unit is not None:
        xlabel = r'$\log_{10}(%s^\mathrm{true}\,/\,%s)$' % (label, unit)
        ylabel = r'$\log_{10}(%s^\mathrm{pred}\,/\,%s)$' % (label, unit)
        res_label = (r'$\log_{10}(%s^\mathrm{pred}\,/\,%s) - '
                      r'\log_{10}(%s^\mathrm{true}\,/\,%s)$'
                      % (label, unit, label, unit))
    else:
        xlabel = r'$\log_{10}(%s^\mathrm{true})$' % label
        ylabel = r'$\log_{10}(%s^\mathrm{pred})$' % label
        res_label = (r'$\log_{10}(%s^\mathrm{pred}) - \log_{10}(%s^\mathrm{true})$'
                      % (label, label))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- left panel: true vs. predicted -----------------------------
    ax1.scatter(x, y, s=5, color='tab:blue')
    ax1.plot([lo, hi], [lo, hi], color='k', linestyle='--', zorder=2)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)

    if show_avg_trend:
        n_bins = 20
        edges = np.linspace(lo, hi, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        median = np.full(n_bins, np.nan)
        perc16 = np.full(n_bins, np.nan)
        perc84 = np.full(n_bins, np.nan)
        for i in range(n_bins):
            in_bin = (x > edges[i]) & (x <= edges[i + 1])
            if np.any(in_bin):
                median[i] = np.nanmedian(y[in_bin])
                perc16[i] = np.nanpercentile(y[in_bin], 16)
                perc84[i] = np.nanpercentile(y[in_bin], 84)

        ax1.errorbar(centers, median, yerr=(median - perc16, perc84 - median),
                      color='tab:red', lw=2, zorder=4)
        ax1.scatter(centers, median, marker='h', s=100, ec='tab:red',
                     fc='darkred', lw=2, zorder=5)

    # --- right panel: residual histogram -----------------------------
    ax2.hist(residuals, bins=np.linspace(-1, 1, 41), density=True, color='tab:blue')
    ax2.set_xlim(-1, 1)
    ax2.set_xlabel(res_label)
    ax2.set_ylabel('Density')

    mean, std = norm.fit(residuals)
    x_fit = np.linspace(*ax2.get_xlim(), 100)
    ax2.plot(x_fit, norm.pdf(x_fit, mean, std), ls='dashed', color='k')
    ax2.text(0.05, 0.95, f'Gaussian fit:\nmean = {mean:.2f}\nsigma = {std:.2f}',
             va='top', ha='left', transform=ax2.transAxes)

    fig.tight_layout()
    if savepath is not None:
        fig.savefig(savepath, bbox_inches='tight')
    plt.show()


def plot_prediction_maps(table, y_true, y_pred, label='y', unit=None,
                           hex_size=15, cmap='viridis', savepath=None, axs = None):
    """
    Side-by-side maps of the true data, the model prediction, and the
    residuals (prediction - true), overplotted with contours of visual
    extinction at Av = 2, 6, 15 mag.

    Parameters
    ----------
    table : astropy.table.Table
        Table containing ``ra_deg``, ``dec_deg`` and ``N(H2)``.
    y_true, y_pred : array-like
        True and predicted values (assumed to be in log10 scale).
    label : str
        LaTeX symbol of the quantity, e.g. ``r'N_\\mathrm{H_2}'``.
    unit : str, optional
        LaTeX unit, e.g. ``r'\\mathrm{cm}^{-2}'``.
    hex_size : float
        Marker size for the hexagonal pixels.
    cmap : str
        Colormap for the true-data and prediction panels.
    savepath : str, optional
        If given, the figure is saved to this path.
    axs: matplotlib axs object of shape (3,), optional
        If given, the plots are made onto pre-defined axes
    """
    x, y = np.asarray(y_true), np.asarray(y_pred)
    residuals = y - x

    xlim = (np.nanmax(table['RA']) - 1 / 60, np.nanmin(table['RA']) + 1 / 60)
    ylim = (np.nanmin(table['DEC']) + 1 / 60, np.nanmax(table['DEC']) - 1 / 60)

    if unit is not None:
        cbar_true = r'$\log_{10}(%s^\mathrm{true}\,/\,%s)$' % (label, unit)
        cbar_pred = r'$\log_{10}(%s^\mathrm{pred}\,/\,%s)$' % (label, unit)
        cbar_res = (r'$\log_{10}(%s^\mathrm{pred}\,/\,%s) - '
                    r'\log_{10}(%s^\mathrm{true}\,/\,%s)$'
                    % (label, unit, label, unit))
    else:
        cbar_true = r'$\log_{10}(%s^\mathrm{true})$' % label
        cbar_pred = r'$\log_{10}(%s^\mathrm{pred})$' % label
        cbar_res = (r'$\log_{10}(%s^\mathrm{pred}) - \log_{10}(%s^\mathrm{true})$'
                    % (label, label))

    contour_levels = np.array([2, 6, 15]) * AV_TO_NH2.value

    if axs is None:
        fig = plt.figure(figsize=(14, 5.5))
        fig.subplots_adjust(wspace=0.05)
        ax1, ax2, ax3 = (fig.add_subplot(1, 3, i) for i in (1, 2, 3))
    else:
        ax1, ax2, ax3 = axs
        fig = ax1.figure

    vmin, vmax = np.nanmin(x), np.nanmax(x)

    im1 = ax1.scatter(table['RA'], table['DEC'], c=x, marker='h',
                       s=hex_size, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar1 = fig.colorbar(im1, ax=ax1, label=cbar_true, location='top')
    cbar1.ax.get_xaxis().labelpad = 10

    im2 = ax2.scatter(table['RA'], table['DEC'], c=y, marker='h',
                       s=hex_size, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar2 = fig.colorbar(im2, ax=ax2, label=cbar_pred, location='top')
    cbar2.ax.get_xaxis().labelpad = 10

    im3 = ax3.scatter(table['RA'], table['DEC'], c=residuals, marker='h',
                       s=hex_size, cmap='coolwarm', vmin=-0.5, vmax=0.5)
    cbar3 = fig.colorbar(im3, ax=ax3, label=cbar_res, location='top')
    cbar3.ax.get_xaxis().labelpad = 10

    for ax in (ax1, ax2, ax3):
        ax.tricontour(table['RA'], table['DEC'], table['N(H2)'],
                       levels=contour_levels, colors='k', linewidths=0.5)
        ax.axis('equal')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('Right ascension (deg)')
        ax.tick_params(axis='y', rotation=90, pad=4)

    ax1.set_ylabel('Declination (deg)')
    for ax in (ax2, ax3):
        ax.tick_params(axis='y', labelleft=False)

    for ax, text in zip((ax1, ax2, ax3), ('True data', 'Predicted data', 'Residuals')):
        ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=14,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='k',
                          lw=1, alpha=0.8))

    if savepath is not None:
        fig.savefig(savepath, bbox_inches='tight')
    if axs is None:
        plt.show()
