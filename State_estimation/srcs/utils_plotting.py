"""
srcs/utils_plotting.py
----------------------
Plotting functions for the dual UKF battery diagnostics notebook.

Functions
---------
plot_cycle_diagnostics      — SOH / SOC / SOC-error subplots for one cycle
plot_concentration_diagnostics — estimated vs reference concentration profiles
plot_summary                — SOH and SOC metrics across all cycles
"""

import numpy as np
import matplotlib.pyplot as plt

font_lab = {'family': 'serif', 'color': 'black', 'size': 12}
font_tit = {'family': 'serif', 'color': 'black', 'size': 14}

# ─────────────────────────────────────────────────────────────────────────────

def plot_cycle_diagnostics(cycle, time_log, Time,
                            soc_log, soc_std_log, soc_err_log, SOC,
                            results_dir = None, save=False, show=True):
    """
    Three-panel plot for a single cycle:
      [0] SOH estimate vs reference (horizontal lines + ±2σ band)
      [1] SOC estimate vs reference (time series + ±2σ band)
      [2] SOC error (time series + ±2σ band)

    Parameters
    ----------
    cycle       : int       — cycle index (for title and filename)
    time_log    : array (T_est,) — timestamps of inner-filter updates [s]
    Time        : array (T_ref,) — full plant time vector [s]
    soc_log     : array (T_est,) — estimated SOC [%]
    soc_std_log : array (T_est,) — SOC 1σ uncertainty [%]
    soc_err_log : array (T_est,) — SOC error  est - ref [%]
    SOC         : array (T_ref,) — reference SOC [%]
    soh_est     : float — estimated SOH [%]
    soh_std     : float — SOH 1σ uncertainty [%]
    LLI         : float — reference LLI [%]
    results_dir : Path  — folder to save the figure
    save / show : bool
    """
    time_min = np.asarray(time_log) / 60
    Time_min = np.asarray(Time) / 60
    soc_arr     = np.asarray(soc_log)
    soc_std_arr = np.asarray(soc_std_log)
    soc_err_arr = np.asarray(soc_err_log)

    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"Cycle {cycle} — Dual UKF  |  reaction-limited SEI",
                  fontsize=font_tit['size'], family=font_tit['family'], y=1.01)

    # ── SOH panel ──────────────────────────────────────────────────────────
    # ax = axs[0]
    # ax.axhline(soh_est, color='tab:orange', lw=2,
    #             label=f"SOH est  {soh_est:.1f} %")
    # ax.axhline(soh_est + 2*soh_std, color='tab:orange', lw=1, ls='--', alpha=0.7)
    # ax.axhline(soh_est - 2*soh_std, color='tab:orange', lw=1, ls='--', alpha=0.7)
    # ax.fill_between([time_min[0], time_min[-1]],
    #                 soh_est - 2*soh_std, soh_est + 2*soh_std,
    #                 color='tab:orange', alpha=0.12)
    # ax.axhline(100 - LLI, color='tab:blue', lw=2, ls='--',
    #             label=f"SOH ref   {100-LLI:.1f} %")
    # ax.set_ylabel("SOH [%]", fontdict=font_lab)
    # ax.legend(fontsize=9, loc='lower left')
    # ax.grid(True)

    # ── SOC panel ──────────────────────────────────────────────────────────
    ax = axs[0]
    ax.plot(time_min, soc_arr, color='tab:orange', lw=1.5, label='SOC est')
    ax.fill_between(time_min,
                    soc_arr - 2*soc_std_arr,
                    soc_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.plot(Time_min, SOC, color='tab:blue', lw=1.5, label='SOC ref')
    ax.set_ylabel("SOC [%]", fontdict=font_lab)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True)

    # ── SOC error panel ────────────────────────────────────────────────────
    ax = axs[1]
    ax.plot(time_min, soc_err_arr, color='tab:red', lw=1.5, label='error')
    ax.fill_between(time_min,
                    soc_err_arr - 2*soc_std_arr,
                    soc_err_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel("Time [min]", fontdict=font_lab)
    ax.set_ylabel("SOC error [%]", fontdict=font_lab)
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    if save:
        if results_dir is None:
            raise ValueError("results_dir must be provided when save=True")

        fig.savefig(results_dir / f"EM_estimation_cycle_{cycle:03d}.png", dpi=150)
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────

def plot_concentration_diagnostics(cycle, time_log, Time,
                                    conc_est, CP, CN,
                                    n_li_est, n_li_init, LLI, Em,
                                    show=True):
    """
    Three-panel concentration diagnostic plot for one cycle:
      [0] Positive electrode: surface and average (est vs ref)
      [1] Negative electrode: surface and average (est vs ref)
      [2] Total lithium content: avg method, surface method, reference

    Parameters
    ----------
    cycle       : int
    time_log    : array (T_est,)   — inner-filter timestamps [s]
    Time        : array (T_ref,)   — plant timestamps [s]
    conc_est    : array (2N, T_est) — estimated concentration profiles (normalised)
    CP          : array (N, T_ref) — reference positive concentration (normalised)
    CN          : array (N, T_ref) — reference negative concentration (normalised)
    n_li_est    : array (T_est,)   — n_li from surface method, inner-filter steps [mol]
    n_li_init   : float            — initial total Li [mol]
    LLI         : float            — reference LLI [%]
    Em          : em instance      — for avg_conc and compute_li_conservation
    show        : bool
    """
    N = Em.N
    time_min = np.asarray(time_log) / 60
    Time_min = np.asarray(Time) / 60

    avg_pos,     avg_neg     = Em.avg_conc(conc_est[:N, :],  conc_est[N:, :])
    avg_pos_ref, avg_neg_ref = Em.avg_conc(CP, CN)

    tot_avg = Em.compute_li_conservation(conc_est[:N, :], conc_est[N:, :], method='avg')
    tot_ref = Em.compute_li_conservation(CP, CN, method='avg')

    fig, axs = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
    fig.suptitle(f"Cycle {cycle} — Concentration diagnostics",
                  fontsize=font_tit['size'], family=font_tit['family'])

    # ── Positive electrode ─────────────────────────────────────────────────
    ax = axs[0]
    ax.plot(time_min, conc_est[N-1, :], ':',  color='tab:orange', label='POS surf est')
    ax.plot(time_min, avg_pos,           '-',  color='tab:orange', label='POS avg est')
    ax.plot(Time_min, CP[-1, :],         '--', color='tab:blue',   label='POS surf ref')
    ax.plot(Time_min, avg_pos_ref,       '-.',  color='tab:blue',   label='POS avg ref')
    ax.set_ylabel('Normalised concentration [-]', fontdict=font_lab)
    ax.set_title('Positive electrode', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    # ── Negative electrode ─────────────────────────────────────────────────
    ax = axs[1]
    ax.plot(time_min, conc_est[-1, :],   ':',  color='tab:orange', label='NEG surf est')
    ax.plot(time_min, avg_neg,           '-',  color='tab:orange', label='NEG avg est')
    ax.plot(Time_min, CN[-1, :],         '--', color='tab:blue',   label='NEG surf ref')
    ax.plot(Time_min, avg_neg_ref,       '-.',  color='tab:blue',   label='NEG avg ref')
    ax.set_ylabel('Normalised concentration [-]', fontdict=font_lab)
    ax.set_title('Negative electrode', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    # ── Total lithium ──────────────────────────────────────────────────────
    ax = axs[2]
    ax.plot(time_min, tot_avg,   '-',  color='tab:orange', label='From estimated concentrations')
    # ax.plot(time_min, n_li_est,  ':',  color='tab:green',  label='n_li avg from filter')
    ax.plot(Time_min, tot_ref,   '--', color='tab:blue',   label='Reference')
    ax.axhline(n_li_init * (1 - LLI/100), color='k', ls='--',
                label=f'n_li target (LLI={LLI:.1f}%)')
    ax.set_ylabel('Lithium [mol]', fontdict=font_lab)
    ax.set_xlabel('Time [min]', fontdict=font_lab)
    ax.set_title('Conservation of Lithium', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────

def plot_cycle_combined(cycle, time_log, Time,
                         soc_log, soc_std_log, soc_err_log, SOC,
                         conc_est, CP, CN,
                         n_li_est, n_li_init, LLI, Em,
                         results_dir=None, save=False, show=True):
    """
    Combined five-panel figure for one cycle — all panels share the same x-axis:
      [0] SOC estimate vs reference (+ ±2σ band)
      [1] SOC error (+ ±2σ band)
      [2] Positive electrode concentrations (est vs ref)
      [3] Negative electrode concentrations (est vs ref)
      [4] Conservation of lithium

    Having all panels in one figure guarantees pixel-perfect x-axis alignment.
    """
    N = Em.N
    time_min = np.asarray(time_log) / 60
    Time_min = np.asarray(Time) / 60

    soc_arr     = np.asarray(soc_log)
    soc_std_arr = np.asarray(soc_std_log)
    soc_err_arr = np.asarray(soc_err_log)

    avg_pos,     avg_neg     = Em.avg_conc(conc_est[:N, :],  conc_est[N:, :])
    avg_pos_ref, avg_neg_ref = Em.avg_conc(CP, CN)
    tot_avg = Em.compute_li_conservation(conc_est[:N, :], conc_est[N:, :], method='avg')
    tot_ref = Em.compute_li_conservation(CP, CN, method='avg')

    fig, axs = plt.subplots(5, 1, figsize=(10, 18), sharex=True)
    fig.suptitle(f"Cycle {cycle} — Dual UKF diagnostics",
                  fontsize=font_tit['size'], family=font_tit['family'], y=1.005)

    # ── [0] SOC ────────────────────────────────────────────────────────────
    ax = axs[0]
    ax.plot(time_min, soc_arr, color='tab:orange', lw=1.5, label='SOC est')
    ax.fill_between(time_min,
                    soc_arr - 2*soc_std_arr,
                    soc_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.plot(Time_min, SOC, color='tab:blue', lw=1.5, label='SOC ref')
    ax.set_ylabel("SOC [%]", fontdict=font_lab)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True)

    # ── [1] SOC error ──────────────────────────────────────────────────────
    ax = axs[1]
    ax.plot(time_min, soc_err_arr, color='tab:red', lw=1.5, label='error')
    ax.fill_between(time_min,
                    soc_err_arr - 2*soc_std_arr,
                    soc_err_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_ylabel("SOC error [%]", fontdict=font_lab)
    ax.legend(fontsize=9)
    ax.grid(True)

    # ── [2] Positive electrode ─────────────────────────────────────────────
    ax = axs[2]
    ax.plot(time_min, conc_est[N-1, :], ':',  color='tab:orange', label='POS surf est')
    ax.plot(time_min, avg_pos,           '-',  color='tab:orange', label='POS avg est')
    ax.plot(Time_min, CP[-1, :],         '--', color='tab:blue',   label='POS surf ref')
    ax.plot(Time_min, avg_pos_ref,       '-.',  color='tab:blue',  label='POS avg ref')
    ax.set_ylabel('Norm. conc. [-]', fontdict=font_lab)
    ax.set_title('Positive electrode', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    # ── [3] Negative electrode ─────────────────────────────────────────────
    ax = axs[3]
    ax.plot(time_min, conc_est[-1, :],   ':',  color='tab:orange', label='NEG surf est')
    ax.plot(time_min, avg_neg,           '-',  color='tab:orange', label='NEG avg est')
    ax.plot(Time_min, CN[-1, :],         '--', color='tab:blue',   label='NEG surf ref')
    ax.plot(Time_min, avg_neg_ref,       '-.',  color='tab:blue',  label='NEG avg ref')
    ax.set_ylabel('Norm. conc. [-]', fontdict=font_lab)
    ax.set_title('Negative electrode', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    # ── [4] Lithium conservation ───────────────────────────────────────────
    ax = axs[4]
    ax.plot(time_min, tot_avg,   '-',  color='tab:orange', label='From estimated conc.')
    ax.plot(Time_min, tot_ref,   '--', color='tab:blue',   label='Reference')
    ax.axhline(n_li_init * (1 - LLI/100), color='k', ls='--',
                label=f'n_li target (LLI={LLI:.1f}%)')
    ax.set_ylabel('Lithium [mol]', fontdict=font_lab)
    ax.set_xlabel('Time [min]', fontdict=font_lab)
    ax.set_title('Conservation of Lithium', fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    if save:
        if results_dir is None:
            raise ValueError("results_dir must be provided when save=True")
        fig.savefig(results_dir / f"EM_estimation_cycle_{cycle:03d}.png", dpi=150)
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────

def plot_ecm_cycle(cycle, time_log, Time,
                   soc_log, soc_std_log, soc_err_log, SOC,
                   results_dir=None, save=False, show=True):
    """
    Two-panel per-cycle figure for the ECM dual filter:
      [0] SOC estimate vs reference (+ ±2σ band)
      [1] SOC error (+ ±2σ band)

    Parameters
    ----------
    cycle       : int
    time_log    : array (T_est,) — inner-filter timestamps [s]
    Time        : array (T_ref,) — plant time vector [s]
    soc_log     : array (T_est,) — estimated SOC [%]
    soc_std_log : array (T_est,) — SOC 1σ uncertainty [%]
    soc_err_log : array (T_est,) — SOC error  est - ref [%]
    SOC         : array (T_ref,) — reference SOC [%]
    results_dir : Path  — folder to save the figure
    save / show : bool
    """
    time_min    = np.asarray(time_log) / 60
    Time_min    = np.asarray(Time) / 60
    soc_arr     = np.asarray(soc_log)
    soc_std_arr = np.asarray(soc_std_log)
    soc_err_arr = np.asarray(soc_err_log)
    soc_rmse    = float(np.sqrt(np.mean(soc_err_arr ** 2)))

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle(f"Cycle {cycle} — Dual ECM UKF  |  RMSE SOC = {soc_rmse:.2f} %",
                  fontsize=font_tit['size'], family=font_tit['family'])

    ax = axs[0]
    ax.plot(time_min, soc_arr, color='tab:orange', lw=1.5, label='SOC est')
    ax.fill_between(time_min,
                    soc_arr - 2*soc_std_arr,
                    soc_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.plot(Time_min, SOC, color='tab:blue', lw=1.5, label='SOC ref')
    ax.set_ylabel("SOC [%]", fontdict=font_lab)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True)

    ax = axs[1]
    ax.plot(time_min, soc_err_arr, color='tab:red', lw=1.5, label='error')
    ax.fill_between(time_min,
                    soc_err_arr - 2*soc_std_arr,
                    soc_err_arr + 2*soc_std_arr,
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel("Time [min]", fontdict=font_lab)
    ax.set_ylabel("SOC error [%]", fontdict=font_lab)
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    if save:
        if results_dir is None:
            raise ValueError("results_dir must be provided when save=True")
        fig.savefig(results_dir / f"ECM_estimation_cycle_{cycle:03d}.png", dpi=150)
    if show:
        plt.show()
    # plt.close()


# ─────────────────────────────────────────────────────────────────────────────

def plot_ecm_soh_history(efc_arr, soh_est_arr, soh_std_arr, soh_ref_arr,
                          cycle, total_efc,
                          results_dir=None, save=False, show=True):
    """
    SOH tracking figure up to the current EFC — called at the end of each cycle.
    Shows estimated SOH (+ ±2σ band) vs reference SOH.
    Silently skips if no outer update has fired yet.

    Parameters
    ----------
    efc_arr     : list/array — EFC values at each outer update
    soh_est_arr : list/array — SOH estimates [%]
    soh_std_arr : list/array — SOH 1σ uncertainties [%]
    soh_ref_arr : list/array — SOH reference values [%]
    cycle       : int        — current cycle index (for title/filename)
    total_efc   : float      — cumulative EFC at end of this cycle
    results_dir : Path       — folder to save the figure
    save / show : bool
    """
    if len(efc_arr) == 0:
        return

    efc = np.asarray(efc_arr)
    est = np.asarray(soh_est_arr)
    std = np.asarray(soh_std_arr)
    ref = np.asarray(soh_ref_arr)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(efc, ref, 'k--', lw=2, label='SOH ref')
    ax.plot(efc, est, 'o-', color='tab:blue', markersize=5, label='SOH est')
    ax.fill_between(efc, est - 2*std, est + 2*std,
                    color='tab:blue', alpha=0.2, label='±2σ')
    ax.set_xlabel("Equivalent Full Cycles (EFC)", fontdict=font_lab)
    ax.set_ylabel("SOH [%]", fontdict=font_lab)
    ax.set_title(f"Cycle {cycle} — SOH tracking  (EFC = {total_efc:.2f})",
                  fontdict=font_tit)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    if save:
        if results_dir is None:
            raise ValueError("results_dir must be provided when save=True")
        fig.savefig(results_dir / f"ECM_SOH_history_cycle_{cycle:03d}.png", dpi=150)
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────

def plot_summary(cycles_all, soh_est_cycles, soh_ref_cycles, soh_std_cycles,
                  soc_err_cycles, soc_cwc_cycles, sei_delta_log,
                  results_dir, save=True, show=True):
    """
    Summary plots across all cycles:
      - SOH estimated vs reference with ±2σ band
      - SOC RMSE (left axis) and CWC (right axis)
      - SEI ΔLLI per outer-filter update (bar chart)

    Parameters
    ----------
    cycles_all      : list of int   — cycle numbers at which outer filter updated
    soh_est_cycles  : list of float — SOH estimate at each update [%]
    soh_ref_cycles  : list of float — SOH reference at each update [%]
    soh_std_cycles  : list of float — SOH 1σ at each update [%]
    soc_err_cycles  : list of float — SOC RMSE per cycle [%]
    soc_cwc_cycles  : list of float — CWC per cycle
    sei_delta_log   : list of float — ΔLLI from SEI model per update [%]
    results_dir     : Path
    save / show     : bool
    """
    # ── SOH ───────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(cycles_all, soh_est_cycles, 'o-', color='tab:orange', label='SOH est')
    ax.plot(cycles_all, soh_ref_cycles, 's--', color='tab:blue',  label='SOH ref')
    ax.fill_between(cycles_all,
                    np.array(soh_est_cycles) - 2*np.array(soh_std_cycles),
                    np.array(soh_est_cycles) + 2*np.array(soh_std_cycles),
                    color='tab:orange', alpha=0.25, label='±2σ')
    ax.set_xlabel("Cycle", fontdict=font_lab)
    ax.set_ylabel("SOH [%]", fontdict=font_lab)
    ax.set_title("SOH estimation — all cycles", fontdict=font_tit)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    if save:
        fig.savefig(results_dir / "SOH_estimation.png", dpi=200)
    if show:
        plt.show()
    plt.close()

    # ── SOC RMSE + CWC ────────────────────────────────────────────────────────
    fig, ax1 = plt.subplots(figsize=(9, 4))
    l1, = ax1.plot(cycles_all, soc_err_cycles, 'o-', color='tab:red',
                    label='RMSE SOC [%]')
    ax1.set_xlabel("Cycle", fontdict=font_lab)
    ax1.set_ylabel("RMSE SOC [%]", color=l1.get_color(), fontdict=font_lab)
    ax1.tick_params(axis='y', colors=l1.get_color())
    ax1.spines['left'].set_color(l1.get_color())
    ax1.grid(True)

    ax2 = ax1.twinx()
    l2, = ax2.plot(cycles_all, soc_cwc_cycles, 's--', color='tab:purple',
                    label='CWC')
    ax2.set_ylabel("CWC", color=l2.get_color(), fontdict=font_lab)
    ax2.tick_params(axis='y', colors=l2.get_color())
    ax2.spines['right'].set_color(l2.get_color())
    ax1.legend(handles=[l1, l2], loc='best')
    ax1.set_title("SOC estimation RMSE & CWC", fontdict=font_tit)
    plt.tight_layout()
    if save:
        fig.savefig(results_dir / "SOC_estimation_rmse_cwc.png", dpi=200)
    if show:
        plt.show()
    plt.close()

    # ── SEI ΔLLI per outer update ─────────────────────────────────────────────
    if sei_delta_log:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.bar(range(1, len(sei_delta_log)+1), sei_delta_log,
                color='tab:green', alpha=0.7)
        ax.set_xlabel("Outer filter update #", fontdict=font_lab)
        ax.set_ylabel("ΔLLI [%]", fontdict=font_lab)
        ax.set_title("SEI model: LLI increment per outer update", fontdict=font_tit)
        ax.grid(True, axis='y')
        plt.tight_layout()
        if save:
            fig.savefig(results_dir / "SEI_delta_LLI.png", dpi=200)
        if show:
            plt.show()
        plt.close()