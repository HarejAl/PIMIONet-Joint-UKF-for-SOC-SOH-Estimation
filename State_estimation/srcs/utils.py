import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pybamm 
pybamm.set_logging_level("ERROR")
from pathlib import Path
## Set 
font_lab = {'family':'serif','color':'black','size':12} # Font for labels
font_tit = {'family':'serif','color':'black','size':14} # Font for labels

import pandas as pd
import matplotlib.pyplot as plt

class BatteryTracker:
    def __init__(self, filter_type='dual'):
        """
        Initializes the tracker. 
        :param filter_type: 'dual' or 'joint'
        """
        self.filter_type = filter_type.lower()
        if self.filter_type not in ['dual', 'joint']:
            raise ValueError("filter_type must be either 'dual' or 'joint'")

        # -- Global Counters (Shared) --
        self.total_efc = 0.0          
        self.soc_prev = None          
        self.efc_accum = 0.0
        
        # -- Global History (Shared) --
        self.hist_efc = []
        self.hist_soh_est = []
        self.hist_soh_std = []
        self.hist_soh_ref = []
        
        # -- Cycle-level History (Shared) --
        # -- Cycle-level History (Shared) --
        self.cycles = []
        self.soc_rmse_cycles = []
        self.soc_cwc_cycles = []
        self.cycle_end_efc = []  
        self.cycle_soh = []  
        self.cycle_soh_std = []  

        # -- Dual Filter Specific Buffers --
        if self.filter_type == 'dual':
            self.hist_sei_delta = []
            self.outer_update_cycles = []
            self.reset_buffer()

    def reset_buffer(self):
        """Clears the short-term buffer (Used by Dual Filter only)."""
        if self.filter_type == 'dual':
            self.conc = []
            self.Pcov = []
            self.curr = []
            self.dt = []
            self.T_K = []
            self.n_li_est = []
            self.efc_accum = 0.0

    def update_efc(self, soc_current):
        """Calculates delta SOC and updates the continuous EFC counters. Works for both."""
        if self.soc_prev is not None:
            delta_soc = abs(float(soc_current) - float(self.soc_prev))
            self.efc_accum += delta_soc
            self.total_efc += (delta_soc / 200.0)
        self.soc_prev = float(soc_current)

    def log_global_soh(self, current_soh_raw, current_soh_std_raw, current_soh_ref, cycle=None, sei_delta=None):
        """Takes a snapshot of the current SOH to plot on the global timeline."""
        self.hist_efc.append(self.total_efc)
        self.hist_soh_est.append(current_soh_raw)
        self.hist_soh_std.append(current_soh_std_raw)
        self.hist_soh_ref.append(current_soh_ref)
        
        if self.filter_type == 'dual':
            if cycle is not None:
                self.outer_update_cycles.append(cycle)
            if sei_delta is not None:
                self.hist_sei_delta.append(sei_delta * 100)
        elif self.filter_type == 'joint':
            # For Joint filter, logging happens strictly at thresholds, so reset local accum
            self.efc_accum = 0.0

    def save_cycle_data(self, cycle, time_log, v_all, i_all, 
                        soc_log, soc_std_log, soc_err_log, results_dir,
                        soh_arr=None, soh_std_arr=None, 
                        current_soh=None, current_soh_std=None):
        """Saves the high-frequency inner loop data to a CSV file dynamically."""
        N_steps = len(time_log)
        
        # Core data shared by both
        data = {
            "Time [s]": time_log,
            "Voltage [V]": np.array(v_all)[:N_steps], 
            "Current [A]": np.array(i_all)[:N_steps],
        }

        # Handle SOH formatting based on filter type
        if self.filter_type == 'joint':
            # Joint filter passes in full arrays
            data["SOH [%]"] = np.array(soh_arr)[:N_steps]
            data["SOH STD [%]"] = np.array(soh_std_arr)[:N_steps]
        else:
            # Dual filter computes cycle mean or relies on fallbacks
            updates_this_cycle = [
                i for i, c in enumerate(self.outer_update_cycles) if c == cycle
            ]
            if updates_this_cycle:
                cycle_mean_soh = np.mean([self.hist_soh_est[i] for i in updates_this_cycle])
                cycle_mean_soh_std = np.mean([self.hist_soh_std[i] for i in updates_this_cycle])
            else:
                if len(self.hist_soh_est) > 0:
                    cycle_mean_soh = self.hist_soh_est[-1]
                    cycle_mean_soh_std = self.hist_soh_std[-1]
                else:
                    cycle_mean_soh = 100.0 - (current_soh * 100.0)
                    cycle_mean_soh_std = current_soh_std * 100.0
            
            data["SOH [%]"] = np.full(N_steps, cycle_mean_soh)
            data["SOH STD [%]"] = np.full(N_steps, cycle_mean_soh_std)

        # Append standard SOC variables
        data["SOC [%]"] = np.array(soc_log)[:N_steps]
        data["SOC STD [%]"] = np.array(soc_std_log)[:N_steps]
        data["SOC error [%]"] = np.array(soc_err_log)[:N_steps]
        data["Cumulative EFC"] = np.full(N_steps, self.total_efc)

        df = pd.DataFrame(data)

        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, f"Estimation_cycle_{cycle:03d}.csv")
        df.to_csv(csv_path, index=False)
        # print(f"Saved cycle {cycle} data to {csv_path}")

    def plot_soh_history(self):
        """Plots the global SOH tracking dynamically named."""
        if len(self.hist_efc) == 0:
            return  # Prevent crash if no updates happened yet

        plt.figure(figsize=(9, 5))
        plt.plot(self.hist_efc, self.hist_soh_ref, 'k--', label='GT SOH', linewidth=2)
        plt.plot(self.hist_efc, self.hist_soh_est, 'b.-', label='Estimated SOH', markersize=8)
        
        est_arr = np.array(self.hist_soh_est)
        std_arr = np.array(self.hist_soh_std)
        plt.fill_between(self.hist_efc, est_arr - 2*std_arr, est_arr + 2*std_arr, 
                         color='blue', alpha=0.2, label='±2σ Confidence')

        # Change title dynamically
        filter_name = "Joint Filter" if self.filter_type == 'joint' else "Dual Filter"
        plt.title(f"{filter_name} SOH Tracking")
        
        plt.xlabel("Equivalent Full Cycles (EFC)")
        plt.ylabel("State of Health (%)")
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.tight_layout()
        plt.show()

def DST(N):
    """
    1 DST profile lasts for 10 mins 
    N is the time i want to repeat the DST profile 
    """

    DST_profile = np.ones([361])
    
    DST_profile[:17] = 0
    DST_profile[17:] = 0.125
    DST_profile[45:] = 0.25
    DST_profile[57:] = -0.125
    DST_profile[65:] = 0
    DST_profile[81:] = 0.125
    DST_profile[105:] = 0.25
    DST_profile[117:] = -0.125
    DST_profile[125:] = 0
    DST_profile[141:] = 0.125
    DST_profile[165:] = 0.25
    DST_profile[177:] = -0.125
    DST_profile[185:] = 0
    DST_profile[201:] = 0.125
    DST_profile[237:] = 1
    DST_profile[245:] = 0.625
    DST_profile[269:] = -0.25
    DST_profile[277:] = 0.25
    DST_profile[309:] = -0.429
    DST_profile[317:] = 0
     
    current = DST_profile
    for i in range(N-1):
        current = np.concatenate((current,DST_profile[1:]), axis = 0)
        
    T_end = 360*N
    n = T_end + 1

    time = np.linspace(0,T_end,n)
        
    return time, current

def variance_weighted_mean(x, P, eps=1e-12):
    x = np.asarray(x).reshape(-1)
    P = np.asarray(P)
    var = np.diag(P)
    w = 1.0 / np.maximum(var, eps)
    sum = np.sum(x*w)
    return sum/np.sum(w)

def get_project_root(marker="PI_MIONet_Filter_Paper"):
    p = Path.cwd().resolve()
    for parent in [p] + list(p.parents):
        if parent.name == marker:
            return parent
    raise RuntimeError("Project root not found")

def compute_cwc(y_true, y_lower, y_upper, mu = 0.95, gamma = 1, eta = 5):
    N = len(y_true)

    # Compute PICP
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    picp = np.sum(in_interval) / N

    # Compute MPIW
    mpiw = np.mean(y_upper - y_lower)

    # Compute CWC
    if picp < mu:
        cwc = mpiw * (1 + gamma * np.exp(-eta * (picp - mu)))
    else:
        cwc = mpiw

    return cwc

def load_cycle(folder_path, k, dT:int = 1, plot = False):
    import os
    import pandas as pd

    # out_dir = "C:\\Users\\alexa\\OneDrive - Politecnico di Milano\\Desktop\\Batteries\\Python codes\\SEI growth\\State estimation\\Simulate_cycles\\cycles_out"  # folder where you saved cycle_###.csv
    out_dir = folder_path # path of the folder

    # list available cycles
    files = sorted([f for f in os.listdir(out_dir) if f.startswith("cycle_") and f.endswith(".csv")])
    if not files:
        raise FileNotFoundError(f"No cycle_###.csv files found in: {out_dir}")

    # print("Available cycles:")
    # for f in files:
    #     # cycle_001.csv -> 1
    #     idx = int(os.path.splitext(f)[0].split("_")[1])
    #     print(f"  {idx:03d}  ->  {f}")

    # choose cycle (edit this number)
    cycle_id = k  # <--- set the cycle you want (1..N)

    path = os.path.join(out_dir, f"cycle_{cycle_id:03d}.csv")
    df = pd.read_csv(path)

    voltage = df["Voltage [V]"].to_numpy()[::dT]
    current = df["Current [A]"].to_numpy()[::dT]
    time    = df["Time [s]"].to_numpy()[::dT]
    soc     = df["SOC [%]"].to_numpy()[::dT]
    Temperature = df["X-averaged cell temperature [C]"].to_numpy()[::dT]

    # Scalar cycle-level metrics — read from summary.csv (cycle-level store).
    # Fall back to per-cycle CSV columns for backward compatibility.
    summary_path = os.path.join(out_dir, "summary.csv")
    lli = lli_mol = capacity = L_sei = None
    if os.path.exists(summary_path):
        summary = pd.read_csv(summary_path)
        row = summary[summary["Cycle"] == cycle_id]
        if not row.empty:
            lli      = float(row["LLI [%]"].values[0])      if "LLI [%]"      in summary.columns else None
            lli_mol  = float(row["LLI [mol]"].values[0])    if "LLI [mol]"    in summary.columns else None
            capacity = float(row["Capacity [A.h]"].values[0]) if "Capacity [A.h]" in summary.columns else None
    # legacy per-cycle fallbacks
    if lli      is None and "LLI [%]"       in df.columns: lli      = float(df["LLI [%]"].iloc[0])
    if lli_mol  is None and "LLI [mol]"     in df.columns: lli_mol  = float(df["LLI [mol]"].iloc[0])
    if capacity is None and "Capacity [A.h]" in df.columns: capacity = float(df["Capacity [A.h]"].iloc[0])
    if "LSEI [m]" in df.columns: L_sei = float(df["LSEI [m]"].iloc[0])

    lli_Ah = lli_mol * pybamm.constants.F / 3600 if lli_mol is not None else None
     
    # dT = np.diff(time)  # time step in seconds
    # print(f'Max time step [s]: {np.max(dT):.3f}')
    # print(f'Min time step [s]: {np.min(dT):.3f}')

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3,1, figsize=(8,6))
        ax[0].plot(time/60, voltage,'navy',linewidth = 1)
        ax[0].set_ylabel('Voltage [V]',fontdict = font_lab)
        ax[0].set_xlabel('Time [min]',fontdict = font_lab)
        ax[0].set_title(f'Cycle {cycle_id}',fontdict = font_tit)
        ax[0].grid(True, linestyle='--', alpha=0.7)
        
        ax[1].plot(time/60, current,'navy',linewidth = 1)
        ax[1].set_ylabel('i [A]',fontdict = font_lab)
        ax[1].set_xlabel('Time [min]',fontdict = font_lab)
        ax[1].grid(True, linestyle='--', alpha=0.7)

        ax[2].plot(time/60, soc, label = 'soc')
        ax[2].set_ylabel('SOC [-]',fontdict = font_lab)
        ax[2].set_xlabel('Time [min]', fontdict = font_lab)
        ax[2].grid(True, linestyle='--', alpha=0.7)
        plt.show()

    out = {
        "cycle_id": cycle_id,
        "time": time,
        "time_min": time / 60,
        "voltage": voltage,
        "current": current,
        "soc": soc,
        "lli": lli,
        "lli_mol": lli_mol,
        "lli_Ah": lli_Ah,
        "capacity": capacity,
        "L_sei": L_sei,
        "Temp [C]": Temperature,
    }
    return out

def load_results(folder_path, k):
    import os
    import numpy as np
    import pandas as pd

    out_dir = folder_path

    files = sorted([f for f in os.listdir(out_dir) if f.startswith("Estimation_cycle_") and f.endswith(".csv")])
    if not files:
        raise FileNotFoundError(f"No cycle_###.csv files found in: {out_dir}")

    # print("Available cycles:")
    # for f in files:
    #     # cycle_001.csv -> 1
    #     idx = int(os.path.splitext(f)[0].split("_")[1])
    #     print(f"  {idx:03d}  ->  {f}")

    # choose cycle (edit this number)
    cycle_id = k  # <--- set the cycle you want (1..N)

    path = os.path.join(out_dir, f"Estimation_cycle_{cycle_id:03d}.csv")
    df = pd.read_csv(path)
    df['time_min'] = df['Time [s]'] / 60

    return df

def lst_sqr1(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    n = len(a)

    B = np.column_stack([b, np.ones(n)])   # [b, 1]
    beta, *_ = np.linalg.lstsq(B, a, rcond=None)
    x, c = beta

    r = a - B @ beta
    p = 2
    if n <= p:
        raise ValueError("Need at least 3 points to estimate covariance (n>2).")

    sigma2 = (r @ r) / (n - p)             # residual variance
    cov_beta = sigma2 * np.linalg.inv(B.T @ B)

    # std dev
    std_x = np.sqrt(cov_beta[0,0])
    std_c = np.sqrt(cov_beta[1,1])

    return x, std_x

def soh_fitting(soc, current, dTime, C_nom, P = None, method='delta'):
    """
    soc np.array
    current np.array
    dTime np.array
    """
    
    # Shift soc by 1 wrt to the current array!!
    a = soc/100
    a -= a[0]
    if method == 'delta':
        a = np.diff(a)
        b = -current * dTime / (C_nom * 3600)
    else:
        b = -np.cumsum(current * dTime) / (C_nom * 3600)
    
    if P is not None:
        w = 1 / P
        w = np.array(w)
    else: 
        w = np.ones(len(a))

    # x, std_x = fit_x_wls(a, b, w)
    # x, std_x = lst_sqr(a, b)
    x, std_x = lst_sqr1(a, b)
    # x, std_x = lst_sqr2(a, b, w)
    SOH = 1.0 / x
    std_SOH = std_x / (x**2)
    # x, cov = wls_fit_xc(a, b, w)
    return SOH, std_SOH

def save_sim(folder, cycle, D):
    import os
    import pickle

    file_name = f"cycle_{cycle}.pkl"

    file_path = os.path.join(folder, file_name)

    with open(file_path, "wb") as f:
        pickle.dump(D, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"saved file {file_path}")

if __name__ == "__main__":
    get_project_root()
    
    folder_path= "State estimation\Data\Simulate_cycles\dfn50cycles1C_dst\Plant"
    c2 = 60
    out = load_cycle(folder_path, 30, plot=True)
    time = out['time']
    voltage_ref = out['voltage']
    current = out['current']    
    soc = out['soc']
    lli = out['lli']
    L_sei = out['L_sei']

    print(f'LLI mean per cycle: {lli:.2f} %')
    print(f'LSEI mean per cycle: {L_sei:.2e} m')

    # out = load_cycle(folder_path, c2)
    # time1 = out['time']
    # voltage_ref1 = out['voltage']
    # current1 = out['current']    
    # soc1 = out['soc']
    # lli1 = out['lli']
    # L_sei1 = out['L_sei']

    # import matplotlib.pyplot as plt

    # plt.figure()
    # plt.plot(time, voltage_ref, label='Cycle 1')
    # plt.plot(time1, voltage_ref1, label=f'Cycle {c2}')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Voltage (V)')
    # plt.title(f'Voltage Profiles for Cycles 1 and {c2}')
    # plt.legend()
    # plt.grid(True)
    # # plt.show()

    # plt.figure()
    # plt.plot(time, current, label='Cycle 1')
    # plt.plot(time1, current1, label=f'Cycle {c2}') 
    # plt.xlabel('Time (s)')
    # plt.ylabel('Current (A)')
    # plt.title(f'Current Profiles for Cycles 1 and {c2}')
    # plt.legend()
    # plt.grid(True)
    # # plt.show()

    # plt.figure()
    # plt.plot(time, soc, label='Cycle 1')
    # plt.plot(time1, soc1, label=f'Cycle {c2}')
    # plt.xlabel('Time (s)')
    # plt.ylabel('State of Charge (%)')
    # plt.title(f'State of Charge Profiles for Cycles 1 and {c2}')
    # plt.legend()    
    # plt.grid(True)
    # # plt.show()

    # plt.figure()
    # plt.plot(soc,voltage_ref, label='Cycle 1')
    # plt.plot(soc1,voltage_ref1, label=f'Cycle {c2}')
    # plt.xlabel('State of Charge (%)')
    # plt.ylabel('Voltage (V)')
    # plt.title(f'Voltage vs State of Charge for Cycles 1 and {c2}')
    # plt.legend()
    # plt.grid(True)
    # plt.show()


    



# class plant():
    
#     def __init__(self, param, N):
#         self.param = param
#         self.C = param['Nominal cell capacity [A.h]']
#         self.N = N
#         x0, x100, y0, y100 = self.SOC_test()
#         self.x0 = x0
#         self.x100 = x100
#         self.y0 = y0
#         self.y100 = y100

#     def UDDS(self, t_eval, CR):
        
#         """
#         1 UDDS profile lasts for 1400 secs 
#         N is the time i want to repeat the DST profile 
#         """
        
#         UDDS = scipy.io.loadmat('UDDS_profile.mat')
#         t = UDDS['t'][:,0]
#         c = UDDS['C'][:,0]
        
#         T_end = t_eval[-1]
#         N = T_end // 1370 + 1
#         N = int(N)
    
#         for i in range(N-1):
#             c = np.concatenate((c,UDDS['C'][:,0]), axis = 0)
        
#         t_aux = np.linspace(0,len(c)-1,len(c))   
#         curr = np.interp(t_eval,t_aux,c)
        
#         current_string = 'UDDS'
    
#         return curr*CR*self.C, current_string

#     def CC(self,t_eval, CR):
#         curr = np.ones((t_eval.shape))*CR*self.C
#         return curr, 'CC'


    
#     def SOC_test(self):
        
#         """
#         This method needs to determine the stoichiometries of Li atoms in electrodes at soc = 0 and soc = 100%
#         """

#         # Determine stochiometries limits (using electrode state of health model)
#         Vmin = self.param["Lower voltage cut-off [V]"]
#         Vmax = self.param["Upper voltage cut-off [V]"]
#         self.param.set_initial_stoichiometries(1)
    
#         # print('V_max {}; V_min {}'.format(Vmax,Vmin))
    
#         parameter_values = pybamm.LithiumIonParameters()
        
#         Q_n  = self.param.evaluate(parameter_values.n.Q_init)
#         Q_p  = self.param.evaluate(parameter_values.p.Q_init)
#         Q_Li = self.param.evaluate(parameter_values.Q_Li_particles_init)
    
#         esoh_solver = pybamm.lithium_ion.ElectrodeSOHSolver(self.param, parameter_values)
#         inputs = {"V_min": Vmin, "V_max": Vmax, "Q_n": Q_n, "Q_p": Q_p, "Q_Li": Q_Li}
#         esoh_sol = esoh_solver.solve(inputs)
    
#         x_100 = esoh_sol["x_100"]
#         y_100 = esoh_sol["y_100"]
#         x_0   = esoh_sol["x_0"]
#         y_0   = esoh_sol["y_0"]
        
#         return x_0, x_100, y_0, y_100
    
#     def ref_solution(self, soc_0, current, t_eval, thermal_model = False):
        
#         """
#         This method computes the reference solution given initial soc and current
#         """
#         if thermal_model:
#             batt_model = pybamm.lithium_ion.DFN(
#                 options = {'thermal' : 'lumped'})  
#         else: 
#             batt_model = pybamm.lithium_ion.DFN()
        
#         self.param.set_initial_stoichiometries(soc_0)
     
#         var_pts = {
#         "x_n": 10,  # negative electrode
#         "x_s": 10,  # separator
#         "x_p": 10,  # positive electrode
#         "r_n": self.N,  # negative particle
#         "r_p": self.N,  # positive particle
#         }
        
#         drive_cycle_power = np.column_stack([t_eval, current])
#         experiment = pybamm.Experiment([pybamm.step.current(drive_cycle_power)])
#         del drive_cycle_power
        
#         sim = pybamm.Simulation(batt_model, parameter_values=self.param, var_pts=var_pts , experiment = experiment)
#         solution = sim.solve()
        
#         ## Results
#         time = solution["Time [min]"].entries # time_pb is automatically cutted at the cut off value 
#         cs_pos_ref =  np.mean(solution["Positive particle concentration"](t_eval),axis=1)
#         cs_neg_ref =  np.mean(solution["Negative particle concentration"](t_eval),axis=1)
#         Temp = solution["X-averaged cell temperature [K]"](t_eval)
#         voltage_ref = solution["Voltage [V]"](t_eval)
        
#         y_ref = np.concatenate((cs_pos_ref,cs_neg_ref),axis=0)
        
#         return t_eval/60, y_ref, voltage_ref, Temp
    
#     def ref_solution_WEXP(self, CR = 1, thermal_model = False):
        
#         """
#         This method computes the reference solution given initial soc and current
#         """
#         if thermal_model:
#             batt_model = pybamm.lithium_ion.DFN(
#                 options = {'thermal' : 'lumped'})  
#         else: 
#             batt_model = pybamm.lithium_ion.DFN()
        
#         self.param.set_initial_stoichiometries(0.05)
     
#         var_pts = {
#         "x_n": 10,  # negative electrode
#         "x_s": 10,  # separator
#         "x_p": 10,  # positive electrode
#         "r_n": self.N-2,  # negative particle
#         "r_p": self.N-2,  # positive particle
#         }

#         N = 1 # Number of cycles

#         C = self.param['Nominal cell capacity [A.h]']

#         # Define a charge/discharge experiment: 5 cycles
#         experiment = pybamm.Experiment([
#             (f"Charge at {C*CR} A until 4.2 V"),
#             ("Hold at 4.2 V until 0.05 C"),
#             ("Rest for 1 minutes"),
#             (f"Discharge at {C*CR} A until 3 V"),
#             ("Rest for 1 minutes")
#         ] * N,
#             period = 2)
        
#         sim = pybamm.Simulation(batt_model, parameter_values=self.param, var_pts=var_pts , experiment = experiment)
#         solution = sim.solve()
        
#         ## Results
#         time = solution["Time [s]"].entries # time_pb is automatically cutted at the cut off value 
#         Tend = int(time[-1])
#         t_eval = np.linspace(0, Tend, int(Tend//2 + 1))
#         cs_pos_ref =  np.mean(solution["Positive particle concentration"](t_eval),axis=1)
#         cs_neg_ref =  np.mean(solution["Negative particle concentration"](t_eval),axis=1)
#         Temp = solution["X-averaged cell temperature [K]"](t_eval)
#         voltage_ref = solution["Voltage [V]"](t_eval)
#         current = solution["Current [A]"](t_eval)
        
#         y_ref = np.concatenate((cs_pos_ref,cs_neg_ref),axis=0)
        
#         return t_eval, y_ref, voltage_ref, Temp, current
    
#     def SOC_calculator(self,y):
#         """
#         This method computes the soc as the average soc of both electrodes
#         Inputs: normalised concentration vector: y = [c_pos, c_neg].T
        
#         Returns: SOC 
#         """
#         POS = y[:self.N]
#         NEG = y[self.N:]
        
#         x0, x100, y0, y100 = self.SOC_test()
                
#         r = np.linspace(0,1,len(POS[:,0]))[:,None]; dr = r[1]; dr_2 = dr/2
#         argument = np.ones(POS.shape)*(r-dr_2)**2*dr
        
#         ## To compute the average concentration inside a spherical particle it is necessary to solve the integral INT[c(r)*dr]0,R / Volume

#         integral_pos = 3*argument*POS
#         pos_avg = np.sum(integral_pos,axis=0)
        
#         integral_neg = 3*argument*NEG
#         neg_avg = np.sum(integral_neg,axis=0)
        
#         SOC_pos = (pos_avg - y0)/(y100-y0)
#         SOC_neg = (neg_avg - x0)/(x100-x0)
        
#         SOC = (SOC_pos + SOC_neg)/2  # Global SOC as the average of both electrodes
        
#         return SOC*100