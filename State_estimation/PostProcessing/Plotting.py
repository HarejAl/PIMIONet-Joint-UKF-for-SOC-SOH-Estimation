import os, sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LogNorm

# Make sure this module is accessible in your working directory or Python path!
import srcs.utils as utils

# ── 1. Configuration & Journal-Ready Styling ──────────────────────────────────
mpl.rcParams.update({
    'font.family'         : 'serif',
    'font.size'           : 10,
    'axes.labelsize'      : 10,
    'xtick.labelsize'     : 9,
    'ytick.labelsize'     : 9,
    'legend.fontsize'     : 9,
    'axes.prop_cycle'     : mpl.cycler('color', [
        '#0072B2', '#D55E00', '#009E73',
        '#E69F00', '#CC79A7', '#56B4E9',
    ]),
    'lines.linewidth'     : 1.5,
    'axes.linewidth'      : 0.8,
    'xtick.direction'     : 'in',
    'ytick.direction'     : 'in',
    'xtick.minor.visible' : True,
    'ytick.minor.visible' : True,
    'xtick.major.size'    : 4,
    'ytick.major.size'    : 4,
    'xtick.minor.size'    : 2,
    'ytick.minor.size'    : 2,
    'xtick.major.width'   : 0.8,
    'ytick.major.width'   : 0.8,
    'xtick.minor.width'   : 0.6,
    'ytick.minor.width'   : 0.6,
    'lines.markersize'    : 4,
    'errorbar.capsize'    : 3,
    'axes.xmargin'        : 0.02,
    'axes.ymargin'        : 0.02,
    'legend.frameon'      : False,
    'savefig.bbox'        : 'tight',
    'savefig.dpi'         : 300,
    **(
        {'text.usetex'        : True,
         'text.latex.preamble': r'\usepackage{amsmath} \usepackage{amssymb}',
         'pgf.texsystem'      : 'pdflatex',
         'pgf.rcfonts'        : False}
        if __import__('shutil').which('latex') else
        {'text.usetex'        : False,
         'mathtext.fontset'   : 'cm'}
    ),
})

mm = 1.25 / 25.4   # mm to inches conversion

# --- Global Style Variables ---
COLOR_ECM = "#0931A0"  
COLOR_EM  = "#D54000"  

SHADING_ALPHA = 0.25 
GRID_STYLE = {'color': 'gray', 'linestyle': '--', 'linewidth': 0.8, 'alpha': 0.3}

# Paths
BASE_DIR = Path(r"c:\Users\alexa\OneDrive - Politecnico di Milano\Desktop\Batteries\Python codes\PI_MIONet_Filter_Paper\State_estimation\Data\Simulate_cycles\Mohtat2020")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

experiments = ['exp1', 'exp2', 'exp3', 'exp_dst', 'exp_dst_10', 'exp_dst_40'] 
labels = ['CS1', 'CS2', 'CS3', 'DST2', 'DST1', 'DST3']

# ── 2. Helper Functions ───────────────────────────────────────────────────────
def get_latest_run(exp_name, method):
    results_dir = BASE_DIR / exp_name / 'Plant' / method
    if not results_dir.exists(): return None
    runs = [int(d.name) for d in results_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    if not runs: return None
    return results_dir / str(max(runs))

def load_data(exp_name, method):
    latest_dir = get_latest_run(exp_name, method)
    if latest_dir is None: return None, None
        
    summary_path = latest_dir / 'summary_per_cycle.pkl'
    detailed_path = latest_dir / 'detailed_cycles.pkl'
    
    summary_data = pickle.load(open(summary_path, 'rb')) if summary_path.exists() else None
    detailed_data = pickle.load(open(detailed_path, 'rb')) if detailed_path.exists() else None
            
    return summary_data, detailed_data

def print_global_metrics():
    """Prints the global lifecycle metrics for all experiments."""
    print("\n" + "═"*60)
    print(" GLOBAL LIFECYCLE METRICS (Averaged across all cycles)")
    print("═"*60)
    
    for exp, label in zip(experiments, labels):
        print(f"\n🔹 {label}")
        for method in ['ECM Joint results', 'EM Joint results']:
            summary, _ = load_data(exp, method)
            if not summary: continue
            
            # SOC Metrics
            mean_soc_rmse = np.mean([s['soc_rmse'] for s in summary])
            mean_soc_cwc = np.mean([s['soc_cwc'] for s in summary])
            
            # SOH Metrics
            soh_est_arr = np.array([s['soh_end'] for s in summary])
            soh_ref_arr = np.array([s['soh_ref'] for s in summary])
            soh_err_arr = soh_est_arr - soh_ref_arr
            soh_rmse = np.sqrt(np.mean(soh_err_arr**2))
            
            soh_std_arr = np.array([s.get('soh_std', 0.0) for s in summary])
            soh_cwc = utils.compute_cwc(
                np.zeros_like(soh_err_arr),
                soh_err_arr - 2 * soh_std_arr,
                soh_err_arr + 2 * soh_std_arr
            )
            
            display_name = "ECM-UKF" if "ECM" in method else "EM-UKF (MIONet)"
            print(f"  [{display_name}]")
            print(f"    SOC -> RMSE: {mean_soc_rmse:.3f}% | CWC: {mean_soc_cwc:.1f}")
            print(f"    SOH -> RMSE: {soh_rmse:.3f}% | CWC: {soh_cwc:.1f}")
    print("═"*60 + "\n")

# ── 3. Plotting Functions ─────────────────────────────────────────────────────

def plot_1_soc_comparison(exp_name='exp2'):
    ecm_summary, ecm_detailed = load_data(exp_name, 'ECM Joint results')
    em_summary, em_detailed = load_data(exp_name, 'EM Joint results')
    
    if not ecm_detailed or not em_detailed: return
        
    cycles_to_plot = [0, -1] 
    titles = ["Fresh Cell", "Degraded Cell"]
    
    zoom_windows = [(0.5, 1), (2.5, 3.3)]  
    inset_positions = [
        [0.4, 0.6, 0.4, 0.35], 
        [0.4, 0.6, 0.4, 0.35]  
    ]
    
    fig, axes = plt.subplots(2, 1, figsize=(85 * mm, 120 * mm), layout='constrained')
    
    print(f"--- Cycle-level metrics for Plot 1 ({exp_name}) ---")
    labels_plot = ['(a)', '(b)']
    
    for i, idx in enumerate(cycles_to_plot):
        ecm_data = ecm_detailed[idx]
        em_data = em_detailed[idx]
        ecm_summ = ecm_summary[idx]
        em_summ = em_summary[idx]
        
        cycle_num = ecm_data['cycle']
        soh_ref = ecm_summ['soh_ref']  
        
        print(f"Cycle {cycle_num} (SOH: {soh_ref:.1f}%):")
        print(f"  ECM-UKF        -> SOC RMSE: {ecm_summ['soc_rmse']:.3f}%, CWC: {ecm_summ['soc_cwc']:.1f}")
        print(f"  EM-UKF (MIONet) -> SOC RMSE: {em_summ['soc_rmse']:.3f}%, CWC: {em_summ['soc_cwc']:.1f}")
        
        t_plant = np.array(ecm_data['Time_plant']) / 3600
        t_ecm = np.array(ecm_data['time_log']) / 3600
        t_em = np.array(em_data['time_log']) / 3600
        
        ecm_soc = np.array(ecm_data['soc_log'])
        ecm_std = np.array(ecm_data['soc_std_log'])
        em_soc = np.array(em_data['soc_log'])
        em_std = np.array(em_data['soc_std_log'])
        
        ax = axes[i]
        
        ax.plot(t_plant, ecm_data['SOC_plant'], 'k--', label='Plant', linewidth=1.0)
        
        ax.plot(t_ecm, ecm_soc, color=COLOR_ECM, label='ECM-UKF', alpha=0.9)
        ax.fill_between(t_ecm, ecm_soc - 2*ecm_std, ecm_soc + 2*ecm_std, 
                        color=COLOR_ECM, alpha=SHADING_ALPHA, linewidth=0)
        
        ax.plot(t_em, em_soc, color=COLOR_EM, label='EM-UKF (MIONet)', alpha=0.9)
        ax.fill_between(t_em, em_soc - 2*em_std, em_soc + 2*em_std, 
                        color=COLOR_EM, alpha=SHADING_ALPHA, linewidth=0)
        
        ax.set_title(f"{labels_plot[i]} {titles[i]} (SOH $\\approx$ {soh_ref:.0f}%)")
        ax.set_ylabel(r'SOC [%]')
        if i == 1: ax.set_xlabel(r'Time [h]')
        
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, **GRID_STYLE, zorder=0)
        
        if i == 0: 
            ax.legend(loc='lower left', framealpha=0.9)
        
        # --- Create Inset Zoom ---
        axins = ax.inset_axes(inset_positions[i]) 
        axins.spines[['top', 'right']].set_visible(False)
        axins.grid(True, **GRID_STYLE, zorder=0)
        
        axins.plot(t_plant, ecm_data['SOC_plant'], 'k--', linewidth=1.0)
        axins.plot(t_ecm, ecm_soc, color=COLOR_ECM, alpha=0.9)
        axins.fill_between(t_ecm, ecm_soc - 2*ecm_std, ecm_soc + 2*ecm_std, 
                           color=COLOR_ECM, alpha=SHADING_ALPHA, linewidth=0)
        
        axins.plot(t_em, em_soc, color=COLOR_EM, alpha=0.9)
        axins.fill_between(t_em, em_soc - 2*em_std, em_soc + 2*em_std, 
                           color=COLOR_EM, alpha=SHADING_ALPHA, linewidth=0)
        
        t_start, t_end = zoom_windows[i]
        mask = (t_plant >= t_start) & (t_plant <= t_end)
        
        if np.any(mask):
            soc_in_window = np.array(ecm_data['SOC_plant'])[mask]
            y_min = np.min(soc_in_window)
            y_max = np.max(soc_in_window)
            y_pad = max((y_max - y_min) * 0.2, 0.5) 
        else:
            y_min, y_max, y_pad = 40, 60, 2 

        axins.set_xlim(t_start, t_end)
        axins.set_ylim(y_min - y_pad, y_max + y_pad)
        
        axins.tick_params(labelbottom=False, bottom=False, labelleft=True, left=True)
        
        ax.indicate_inset_zoom(axins, edgecolor="black", alpha=0.4)
    
    fig.suptitle("Cycle-level SOC Comparison", fontsize=12, y=1.05)
    fig.savefig(OUTPUT_DIR / 'plot_1_soc_comparison.pdf')


def plot_2_soh_averaged(exp_name='exp_dst', show_cwc=False):
    ecm_summary, _ = load_data(exp_name, 'ECM Joint results')
    em_summary, _ = load_data(exp_name, 'EM Joint results')
    
    if not ecm_summary or not em_summary: return
        
    efc = np.array([s['efc'] for s in ecm_summary])
    soh_ref = np.array([s['soh_ref'] for s in ecm_summary])
    
    ecm_soh_avg = np.array([s['soh_avg'] for s in ecm_summary])
    em_soh_avg = np.array([s['soh_avg'] for s in em_summary])
    
    ecm_soh_std = np.array([s.get('soh_std', 0.0) for s in ecm_summary])
    em_soh_std = np.array([s.get('soh_std', 0.0) for s in em_summary])
    
    ecm_soc_rmse = np.array([s['soc_rmse'] for s in ecm_summary])
    em_soc_rmse = np.array([s['soc_rmse'] for s in em_summary])
    
    ecm_soc_cwc = np.array([s['soc_cwc'] for s in ecm_summary])
    em_soc_cwc = np.array([s['soc_cwc'] for s in em_summary])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(85 * mm, 120 * mm), layout='constrained')
    
    # ─── Subplot 1 ───────────────────────────────────────────
    ax1.plot(efc, soh_ref, 'k--', label='Plant')
    
    ax1.plot(efc, ecm_soh_avg, 'o-', color=COLOR_ECM, label='ECM-UKF')
    ax1.fill_between(efc, ecm_soh_avg - 2*ecm_soh_std, ecm_soh_avg + 2*ecm_soh_std, 
                     color=COLOR_ECM, alpha=SHADING_ALPHA, linewidth=0)
    
    ax1.plot(efc, em_soh_avg, '*-', color=COLOR_EM, label='EM-UKF (MIONet)')
    ax1.fill_between(efc, em_soh_avg - 2*em_soh_std, em_soh_avg + 2*em_soh_std, 
                     color=COLOR_EM, alpha=SHADING_ALPHA, linewidth=0)
    
    ax1.set_title(f'(a) Estimated SOH')
    ax1.set_ylabel(r'SOH [%]')
    ax1.spines[['top', 'right']].set_visible(False)
    ax1.grid(True, **GRID_STYLE, zorder=0)
    
    # ─── Subplot 2 ───────────────────────────────────────────
    ax2.plot(efc, ecm_soc_rmse, 'o', color=COLOR_ECM)
    ax2.plot(efc, em_soc_rmse, '*', color=COLOR_EM)
    
    ax2.set_title(f'(b) Cycle-averaged SOC RMSE')
    ax2.set_xlabel(r'EFC')
    ax2.set_ylabel(r'SOC RMSE [%]')
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.grid(True, **GRID_STYLE, zorder=0)
    
    if show_cwc:
        ax3 = ax2.twinx()
        ax3.plot(efc, ecm_soc_cwc, color=COLOR_ECM, linestyle=':')
        ax3.plot(efc, em_soc_cwc, color=COLOR_EM, linestyle=':')
        
        ax3.set_ylabel(r'CWC Score')
        ax3.spines[['top']].set_visible(False)
        
    # ─── Unified Legend ──────────────────────────────────────
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='k', linestyle='--', label='Plant (Truth)'),
        Line2D([0], [0], color=COLOR_ECM, lw=1.5, label='ECM-UKF'),
        Line2D([0], [0], color=COLOR_EM, lw=1.5, label='EM-UKF (MIONet)')
    ]
    
    if show_cwc:
        legend_elements.append(Line2D([0], [0], color='gray', linestyle=':', label='CWC Score (Right Axis)'))
        
    ax1.legend(handles=legend_elements, loc='upper right', framealpha=0.9)
    
    fig.savefig(OUTPUT_DIR / 'plot_2_soh_averaged.pdf')


def plot_3_combined_performance():
    
    fig, ax = plt.subplots(figsize=(95 * mm, 90 * mm), layout='constrained')
    
    scatter_data = []
    for exp, label in zip(experiments, labels):
        for method, marker in [('ECM Joint results', 's'), ('EM Joint results', 'o')]:
            summary, _ = load_data(exp, method)
            if not summary: continue
            
            # 1. SOC Metrics
            mean_soc_rmse = np.mean([s['soc_rmse'] for s in summary])
            mean_soc_cwc = np.mean([s['soc_cwc'] for s in summary])
            
            # 2. SOH Metrics
            soh_est_arr = np.array([s['soh_end'] for s in summary])
            soh_ref_arr = np.array([s['soh_ref'] for s in summary])
            soh_err_arr = soh_est_arr - soh_ref_arr
            soh_rmse = np.sqrt(np.mean(soh_err_arr**2))
            
            # Compute SOH CWC
            soh_std_arr = np.array([s.get('soh_std', 0.0) for s in summary])
            soh_cwc = utils.compute_cwc(
                np.zeros_like(soh_err_arr),
                soh_err_arr - 2 * soh_std_arr,
                soh_err_arr + 2 * soh_std_arr
            )
            
            # 3. Compute the AVERAGE CWC between SOC and SOH
            mean_combined_cwc = (mean_soc_cwc + soh_cwc) / 2.0
            
            scatter_data.append({'exp': exp, 'label': label, 'method': method, 'marker': marker,
                                 'x': soh_rmse, 'y': mean_soc_rmse, 'cwc': mean_combined_cwc})

    if not scatter_data: return

    # Calculate global max distance to scale axis and rings perfectly
    max_dist = max([np.sqrt(d['x']**2 + d['y']**2) for d in scatter_data])
    max_limit = max_dist * 1.1  # 10% padding
    
    # Create evenly spaced radii rings using the global GRID_STYLE
    radii = np.linspace(max_limit * 0.2, max_limit, 5)
    for r in radii:
        circle = Circle((0, 0), r, fill=False, zorder=0, **GRID_STYLE)
        ax.add_patch(circle)

    # ── LogNorm added for colorbar ──
    all_cwc = [d['cwc'] for d in scatter_data]
    vmin, vmax = min(all_cwc), max(all_cwc)
    
    if vmin <= 0:
        vmin = 1e-2 
        
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = 'viridis' 
    
    scatters = []
    for d in scatter_data:
        sc = ax.scatter(d['x'], d['y'], c=[d['cwc']], cmap=cmap, norm=norm,
                        marker=d['marker'], s=80, edgecolors='black', linewidth=0.5, zorder=5)
        scatters.append(sc)
        
        ax.text(d['x'] + 0.1, d['y'], f"{d['label']}", fontsize=9, va='center', ha='left')
        
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cbar = fig.colorbar(scatters[0], cax=cax)
    cbar.set_label('Mean CWC Score (SOC & SOH)') # Updated label
    cbar.outline.set_visible(False)
    
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', label='ECM-UKF', markerfacecolor='gray', 
               markeredgecolor='black', markersize=12),
        Line2D([0], [0], marker='o', color='w', label='EM-UKF (MIONet)', markerfacecolor='gray', 
               markeredgecolor='black', markersize=12)
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    
    ax.set_title('Combined Performance Map')
    ax.set_xlabel(r'SOH RMSE [%]')
    ax.set_ylabel(r'SOC RMSE [%]')
    ax.spines[['top', 'right']].set_visible(False)
    
    ax.set_xlim(left=0, right=max_limit)
    ax.set_ylim(bottom=0, top=max_limit)
    ax.set_aspect('equal', adjustable='box')
    
    fig.savefig(OUTPUT_DIR / 'plot_3_combined_performance.pdf')
    

# ── 4. Execution ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print(f"Figures will be saved to: {OUTPUT_DIR.absolute()}")
    
    print_global_metrics()
    
    print("Generating Plot 1: SOC Comparison")
    plot_1_soc_comparison('exp_dst')
    
    print("Generating Plot 2: Cycle Averaged SOH")
    plot_2_soh_averaged('exp2', show_cwc=False)
    
    print("Generating Plot 3: Combined Performance Map")
    plot_3_combined_performance()

    plt.show()
    
    print("All plots successfully generated and saved!")