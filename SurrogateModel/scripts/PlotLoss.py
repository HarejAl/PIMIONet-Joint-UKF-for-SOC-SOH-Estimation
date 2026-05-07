
"""
PLOTTING training loss and some other figures for the papaer
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import os
import re

mpl.rcParams.update({
    'font.family'         : 'serif',       # Computer Modern — the default LaTeX font
    'font.size'           : 10,            # body text size (most journals use 10 pt)
    'axes.labelsize'      : 10,            # axis-label size matches body text
    'xtick.labelsize'     : 9,             # tick labels one point smaller
    'ytick.labelsize'     : 9,
    'legend.fontsize'     : 9,             # legend text one point smaller
    'axes.prop_cycle'     : mpl.cycler('color', [   # Okabe–Ito colorblind-safe palette
        '#0072B2', '#D55E00', '#009E73',
        '#E69F00', '#CC79A7', '#56B4E9',
    ]),
    'lines.linewidth'     : 1.5,           # slightly thicker for print clarity
    'axes.linewidth'      : 0.8,           # thinner axis frame
    'xtick.direction'     : 'in',          # inward ticks — journal standard
    'ytick.direction'     : 'in',
    'xtick.minor.visible' : True,          # show minor ticks
    'ytick.minor.visible' : True,
    'xtick.major.size'    : 4,             # longer than the 3.5 default
    'ytick.major.size'    : 4,
    'xtick.minor.size'    : 2,             # half of major — proportional
    'ytick.minor.size'    : 2,
    'xtick.major.width'   : 0.8,           # match axes.linewidth
    'ytick.major.width'   : 0.8,
    'xtick.minor.width'   : 0.6,           # thinner for visual hierarchy
    'ytick.minor.width'   : 0.6,
    'lines.markersize'    : 4,             # smaller markers for print scale
    'errorbar.capsize'    : 3,             # visible end-caps (default is 0)
    'axes.xmargin'        : 0.02,          # hug the data (default is 0.05)
    'axes.ymargin'        : 0.02,
    'legend.frameon'      : False,         # no legend box
    'savefig.bbox'        : 'tight',       # tight bounding box by default
    'savefig.dpi'         : 300,           # publication-quality resolution
    **(                                    # LaTeX if installed, else fallback
        {'text.usetex'        : True,              # real LaTeX for all text
         'text.latex.preamble': r'\usepackage{amsmath} \usepackage{amssymb}',
         'pgf.texsystem'     : 'pdflatex',         # consistent PGF export
         'pgf.rcfonts'       : False}               # let LaTeX control fonts
        if __import__('shutil').which('latex') else
        {'text.usetex'        : False,             # no TeX install found
         'mathtext.fontset'  : 'cm'}               # Computer Modern via mathtext
    ),
})

# figure size helpers: mm and cm to inches (75 mm = single column, 170 mm = double column)
mm = 1 / 25.4
cm = 10 * mm

# Plotting
plot = True

if plot == True: 

    # Load the saved attributes from the CSV file:
    folder_name = r'SurrogateModel\runs\Mohtat2020\Negative'
    csv_file_name = 'metrics.csv'
    log_file_name = 'training.log'

    csv_file_path = os.path.join(folder_name, csv_file_name)
    log_file_path = os.path.join(folder_name, log_file_name)

    # --- 1. Parse the Log File for Optimizer Change ---
    Ep_optimizer = 240  # Default fallback just in case

    try:
        with open(log_file_path, 'r') as log_file:
            for line in log_file:
                # Look for the specific early stopping trigger line
                if "Early stopping" in line:
                    # Extract the digits immediately following 'epoch='
                    match = re.search(r"epoch=(\d+)", line)
                    if match:
                        Ep_optimizer = int(match.group(1))
                        print(f"Found optimizer change at epoch: {Ep_optimizer}")
                        break  # We only want the *first* time it triggers
    except FileNotFoundError:
        print(f"Warning: {log_file_path} not found. Falling back to Ep_optimizer = {Ep_optimizer}")

    df = pd.read_csv(csv_file_path)
    num_epochs = len(df)

    # Extract losses (ignoring dd_loss as requested)
    training_loss = df['train_loss'].values[:num_epochs]
    validation_loss = df['val_loss'].values[:num_epochs]
    pde_loss = df['pde_loss'].values[:num_epochs] # Extracted in case you want to plot them later
    ic_loss = df['ic_loss'].values[:num_epochs]   # Extracted in case you want to plot them later
    bc_loss = df['bc_loss'].values[:num_epochs]   # Extracted in case you want to plot them later

    epochs = np.arange(1, num_epochs + 1)

    min_val_loss_epoch = np.argmin(validation_loss) + 1
    min_val_loss = validation_loss[min_val_loss_epoch - 1]
    
    fig, ax = plt.subplots(
    figsize=(190 * mm, 120 * mm),
    layout='constrained',          # no overlapping labels, ever
    )

    
    ax.plot(epochs[:Ep_optimizer], training_loss[:Ep_optimizer], '#0072B2', label='Training Loss (Adam)')
    ax.plot(epochs[:Ep_optimizer], validation_loss[:Ep_optimizer], '#56B4E9', label='Validation Loss (Adam)')
    ax.plot(epochs[Ep_optimizer-1:], training_loss[Ep_optimizer-1:], '#D55E00', label='Training Loss (LBFGS)')
    ax.plot(epochs[Ep_optimizer-1:], validation_loss[Ep_optimizer-1:], '#E69F00', label='Validation Loss (LBFGS)')

    ax.axvline(x=Ep_optimizer, color='gray', linestyle='--')
    ax.text(Ep_optimizer+5, max(max(training_loss)*1e-5, max(validation_loss))*0.2, 'Optimizer Change', rotation=90, verticalalignment='center', color='gray')

    ax.scatter(min_val_loss_epoch, min_val_loss, color='#D55E00', zorder=2.5)
    ax.annotate(f'Min Validation Loss\nEpoch {min_val_loss_epoch}',
                xy=(min_val_loss_epoch, min_val_loss),
                xytext=(min_val_loss_epoch - 50, min_val_loss + 1e-7))

    ax.set_title('Training and Validation Loss')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.set_yscale('log')
    ax.legend(loc='center left')
    ax.set_xlim(0, max(epochs) + 1)
    plt.show()



plot = False
if plot:
    # Create subplot figure (1 row, 3 columns)
    fig, axes = plt.subplots(1, 3, figsize=(190*mm, 80*mm))
    
    class GRF():
        def __init__(self, T, length_scale, N):
            from sklearn.gaussian_process.kernels import RBF
            self.N = N
            self.x = np.linspace(0, T, num=N)[:, None]
            K = RBF(length_scale=length_scale)
            self.K = K(self.x)
            self.L = np.linalg.cholesky(self.K + 1e-13 * np.eye(self.N))
    
        def random(self, size):
            u = np.random.randn(self.N, size)
            return np.dot(self.L, u).T
        
        def eval_batch(self, features, xs):
            # tanh = 0.5+np.tanh(xs*10-5).T*0.5
            pippo = np.vstack([np.interp(xs, np.ravel(self.x), y).T for y in features])
            pippo_min = pippo[:,0]
            pluto = pippo - pippo_min.reshape(len(features[:,0]),1)
            return pluto/10
    
    space = GRF(T=1, length_scale=0.3, N=20)
    features = space.random(10)
    x = np.linspace(0,1,100)
    y = space.eval_batch(features,x)
    sensors = np.linspace(0,1,50)
    y_sensors = space.eval_batch(features,sensors)

    for i in range(y.shape[0]):
        if i == 0:
            axes[0].plot(x, y[i], 'k', alpha=0.7, label='Continous profile')
            axes[0].plot(sensors, y_sensors[i], '*', color='k', alpha=0.7, label='Sensor points')
        else:
            axes[0].plot(x, y[i], alpha=0.7)
            axes[0].plot(sensors, y_sensors[i], '*', alpha=0.7)

    axes[0].set_xlabel('Adimensional radial coordinate ($r$)')
    axes[0].set_ylabel('Adimensional concentration ($c$)')
    axes[0].grid(False)
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=1)
    
    # axes[0].spines['right'].set_visible(False)
    # axes[0].spines['top'].set_visible(False)
    
    from matplotlib.ticker import FormatStrFormatter
    axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    
    #####################################
    from scipy.stats import norm
    
    # Gaussian distribution parameters
    mu, sigma = 0, 1
    
    # Generate Gaussian distribution data for curve plotting
    x = np.linspace(-4, 4, 100)
    y = norm.pdf(x, mu, sigma)
    
    # Sample points from Gaussian distribution
    num_samples = 100
    sampled_points = np.random.normal(mu, sigma, num_samples)
    
    # Plotting in the middle subplot (axes[1])
    axes[1].plot(x, y, color='black', label='Normal Distribution')
    axes[1].fill_between(x, y, color='lightgray', alpha=0.7)
    axes[1].plot(sampled_points, np.zeros_like(sampled_points), 'o', color='#D55E00', label='Sampled Points')

    axes[1].set_xlabel('C-Rate')
    axes[1].set_ylabel('Probability Density')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=1)
    axes[1].grid(False)
    
    axes[1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    
    # Remove unnecessary top/right spines from the middle plot
    # axes[1].spines['right'].set_visible(False)
    # axes[1].spines['top'].set_visible(False)
      
    #####################################
    import torch
    soboleng = torch.quasirandom.SobolEngine(dimension=2)
    points_pde =  soboleng.draw(250).detach().numpy()
    points_ic =  soboleng.draw(50).detach().numpy()
    points_ic[:,0] = 0 
    points_bc =  soboleng.draw(50).detach().numpy()
    points_bc[:,1] = 1
    
    axes[2].fill_between([0,1],[1,1], color='lightgray', alpha=0.7, label = 'Domain')
    axes[2].plot(points_pde[:,0], points_pde[:,1], 'ko', markersize=3, label='PDE')
    axes[2].plot(points_ic[:,0], points_ic[:,1], 'ro', markersize=3, label='IC')
    axes[2].plot(points_bc[:,0], points_bc[:,1], 'bo', markersize=3, label='BC')
    points_bc[:,1] = 0
    axes[2].plot(points_bc[:,0], points_bc[:,1], 'bo', markersize=3)
    
    
    axes[2].set_xlabel('Adimensional time ($t$)')
    axes[2].set_ylabel('Adimensional radial coordinate ($r$)')
    axes[2].grid(False)
    axes[2].legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2)
    
    plt.tight_layout()
    plt.show()
    
