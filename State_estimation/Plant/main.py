import os
import numpy as np
import pandas as pd
import pybamm
from pathlib import Path
from scipy.interpolate import interp1d

"""
================================================================================
BATTERY DEGRADATION SIMULATOR (PyBaMM)
================================================================================
Simulates long-term cycling degradation of a lithium-ion battery using the
physics-based Doyle-Fuller-Newman (DFN) model with SEI growth and lumped
thermal dynamics.

HOW IT WORKS
------------
The user defines a single representative cycle (the "unit cycle"), which is
then repeated N times to form the full experiment. Each unit cycle is a
sequence of PyBaMM steps and can be freely customized:

  Standard CC-CV  (DST_profile = False):
      Rest → CC Discharge → Rest → CC Charge → CV Charge

  DST drive cycle (DST_profile = True):
      Four successive DST discharge pulses → Rest → CC Charge → CV Charge
      The DST profile is a standardised current sequence (360 s long) that
      mimics real-world variable-load conditions.

CUSTOMISATION OPTIONS
---------------------
  pm            : Parameter dataset for the cell chemistry.
                  Supported: 'Ai2020', 'Mohtat2020', 'Marquis2019'
                  Each dataset ships its own stoichiometric-limit lookup table
                  (PlantParameters/stoich_limits_vs_lli_<pm>.csv) used to
                  recompute SOC correctly as lithium inventory degrades.

  N             : Number of complete charge/discharge cycles to simulate.

  CR            : C-rate applied during CC charge and discharge steps.

  T_amb         : Ambient (and initial) cell temperature [°C].

  DST_profile   : Switch between standard CC-CV cycling (False) and the
                  Dynamic Stress Test drive-cycle profile (True).

  one_cycle     : The list of PyBaMM steps that defines a single cycle.
                  Edit this list directly to implement partial cycles,
                  multi-step protocols, or any custom current profile.

DEGRADATION PHYSICS
-------------------
  - SEI growth (electron-coupled reaction-limited) consumes cyclable lithium,
    causing capacity fade and impedance rise over time.
  - Stoichiometric limits (x0, x100, y0, y100) are interpolated as a function
    of the current Loss of Lithium Inventory (LLI) so that SOC stays accurate
    throughout the simulation.
  - Simulation terminates early if capacity falls to 75 % (I kept some margin to set EoL at 80 or 75%)

OUTPUTS
-------
  Signals/DB_<pm>/
      cycle_NNN.csv   – per-cycle time series: V, I, Temperature, SOC
      summary.csv     – per-cycle scalars: EFC, LLI, capacity, cyclable capacity
      model_config.json – full model & parameter record for reproducibility
================================================================================
"""

# ==============================================================================
# 1. HELPER FUNCTIONS
# ==============================================================================

def set_interp(path):
    """
    Reads a reference CSV mapping Loss of Lithium Inventory (LLI) to 
    stoichiometric limits (x0, x100, y0, y100) for the anode and cathode.
    Returns 1D interpolation functions to dynamically look up these limits 
    based on current LLI.
    """
    df = pd.read_csv(path)
    
    # Extract columns
    lli  = df["LLI [%]"].to_numpy(dtype=float)
    x0   = df["x0"].to_numpy(dtype=float)
    x100 = df["x100"].to_numpy(dtype=float)
    y0   = df["y0"].to_numpy(dtype=float)
    y100 = df["y100"].to_numpy(dtype=float)

    # Ensure data is sorted by LLI for accurate interpolation
    order = np.argsort(lli)
    lli, x0, x100, y0, y100 = lli[order], x0[order], x100[order], y0[order], y100[order]

    # Helper to generate a safe linear interpolator
    def make_interp(y):
        return interp1d(
            lli, y,
            kind="linear",
            bounds_error=False,
            fill_value=(y[0], y[-1]) # Extrapolate safely at boundaries
        )

    return make_interp(x0), make_interp(x100), make_interp(y0), make_interp(y100)

def SOC_calculator(POS, NEG, Lli):
    """
    Computes the true State of Charge (SOC) by integrating the lithium 
    concentration over the volume of the electrode particles, adjusting for 
    the shifting stoichiometry limits caused by LLI.
    
    Inputs:
        POS: X-averaged positive particle concentration matrix
        NEG: X-averaged negative particle concentration matrix
        Lli: Current Loss of Lithium Inventory [%]
    Returns:
        True SOC [%]
    """
    # Create radial integration vector (assuming normalized particle radius r from 0 to 1)
    r = np.linspace(0, 1, len(POS[:,0]))[:,None]
    dr = r[1]
    dr_2 = dr / 2
    
    # Volume element for spherical particle integration
    argument = np.ones(POS.shape) * (r - dr_2)**2 * dr
    
    # Volume-averaged concentration for positive electrode
    integral_pos = 3 * argument * POS
    pos_avg = np.sum(integral_pos, axis=0)
    
    # Volume-averaged concentration for negative electrode
    integral_neg = 3 * argument * NEG
    neg_avg = np.sum(integral_neg, axis=0)

    # Get current stoichiometric limits based on cell degradation
    x0 = f_x0(Lli)
    x100 = f_x100(Lli)
    y0 = f_y0(Lli)
    y100 = f_y100(Lli)
    
    # Calculate SOC based on available lithium windows
    SOC_pos = (pos_avg - y0) / (y100 - y0)
    SOC_neg = (neg_avg - x0) / (x100 - x0)
    
    # Average the two electrodes for overall cell SOC
    SOC = (SOC_pos + SOC_neg) / 2
    
    return SOC * 100

def lli_cutoff(variables):
    """Event triggered when cell loses 25% of its lithium inventory."""
    return 25.0 - variables["Loss of lithium inventory [%]"] 

def V_cutoff(variables):
    """Event triggered when cell hits the absolute minimum safe voltage."""
    return variables["Voltage [V]"] - V_min

def DST(N):
    """
    Generates a Dynamic Stress Test (DST) power/current profile.
    1 DST profile lasts for 360 seconds (6 minutes).
    N defines how many times to repeat the profile.
    """
    DST_profile = np.ones([361])
    
    # Hardcoded DST profile segments (scaled fractions of max power/current)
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
     
    # Repeat the profile N times
    current = DST_profile
    for i in range(N-1):
        current = np.concatenate((current, DST_profile[1:]), axis=0)
        
    T_end = 360 * N
    n = T_end + 1
    time = np.linspace(0, T_end, n)
        
    return time, current

# ==============================================================================
# 2. EXPERIMENT SETTINGS & CONFIGURATION
# ==============================================================================

T_amb = 10                  # Ambient Temperature [°C]
N = 40                     # Total number of cycles to simulate
CR = 1                      # C-rate for standard charging/discharging
period_s = 1                # Output data sampling period [s]
PROJECT_ROOT = Path.cwd()
pm = 'Mohtat2020'           # Selected parameter set ('Ai2020', 'Mohtat2020', 'Marquis2019')
DST_profile = True         # Toggle between standard CC-CV or DST driving profile
SAVE = True
save_concentrations = False  # If True, save cp/cn particle-concentration arrays as .npy

# Setup output directory.
# Layout:  Data/Simulate_cycles/<pm>/exp<N>/Plant
#   pm    -> parameter set / chemistry
#   exp<N> -> auto-incremented experiment index (never overwritten)
dataset_root = os.path.join("State_estimation", "Data", "Simulate_cycles", pm)
exp_idx = 1
while os.path.exists(os.path.join(dataset_root, f"exp{exp_idx}")):
    exp_idx += 1
run_name = f"exp{exp_idx}"
out_dir  = os.path.join(dataset_root, run_name, "Plant")

# Load interpolation functions for the chosen cell chemistry
f_x0, f_x100, f_y0, f_y100 = set_interp(f"State_estimation\\Data\\Parameters\\stoich_limits_vs_lli_{pm}.csv")

# Pre-compute total Li inventory at BOL [mol] for LLI unit conversion
# n_li_total = A*(L_p*ε_p*csp_max*y0 + L_n*ε_n*csn_max*x0)  at LLI=0
# def _n_li_total_bol(p, fx0, fy0):
#     A   = p['Electrode width [m]'] * p['Electrode height [m]']
#     n_p = A * p['Positive electrode thickness [m]'] * p['Positive electrode active material volume fraction'] \
#             * p['Maximum concentration in positive electrode [mol.m-3]'] * float(fy0(0))
#     n_n = A * p['Negative electrode thickness [m]'] * p['Negative electrode active material volume fraction'] \
#             * p['Maximum concentration in negative electrode [mol.m-3]'] * float(fx0(0))
#     return n_p + n_n

# ==============================================================================
# 3. PYBAMM MODEL DEFINITION
# ==============================================================================

# Initialize the Doyle-Fuller-Newman (DFN) model
# - "SEI": electron-coupled reaction limited (models SEI growth on the anode)
# - "thermal": lumped (assumes uniform temperature across the cell)
model = pybamm.lithium_ion.SPMe({
    "SEI": "ec reaction limited",
    # "lithium plating": "irreversible", 
    # "loss of active material": "current-driven",
    "thermal" : "lumped" 
})

# Load base parameters for the chosen cell
param = pybamm.ParameterValues(pm)
param['Ambient temperature [K]'] = 273.15 + T_amb 
param['Initial temperature [K]'] = param['Ambient temperature [K]'] 

# Dictionary of SEI kinetic rate constants tuned for specific cells
sei_rates = {
    'Mohtat2020': 5e-15,
    'Ai2020': 1e-14,
    'Marquis2019': 1e-10,
    'OKane2022': 1e-12
}

# Apply the specific SEI rate if the model exists in our dictionary
if pm in sei_rates:
    param.update({"SEI kinetic rate constant [m.s-1]": sei_rates[pm]})

print(f'Selected dataset: {pm}')
print(f"J0_sei set to {param['SEI kinetic rate constant [m.s-1]']}")
F = param['Faraday constant [C.mol-1]']

# Reset stoichiometry limits to assume a fully healthy cell at start
param.set_initial_stoichiometries(1)

# Extract nominal capacity and calculate actual applied current [A]
C_Ah = param["Nominal cell capacity [A.h]"]
I_ch = C_Ah * CR  
I_disch = C_Ah * CR

# Extract safe voltage windows
V_min = param["Lower voltage cut-off [V]"]
V_max = param["Upper voltage cut-off [V]"]
print(f'V_min = {V_min} V, V_max = {V_max} V')

# Define custom termination criteria for the solver
lli_termination = pybamm.step.CustomTermination(name="LLI [%]", event_function=lli_cutoff)
V_termination   = pybamm.step.CustomTermination(name="V [V]", event_function=V_cutoff)

# ==============================================================================
# 4. EXPERIMENT PROTOCOL BUILDER
# ==============================================================================

if DST_profile:
    # ------------------------------------------------------------------
    # PROFILE: Dynamic Stress Test (DST)
    # WARNING: Highly dynamic profiles increase solver time significantly.
    # ------------------------------------------------------------------
    CR_dst = 2
    T_dst, I_dst = DST(10) # 10 DST blocks
    drive_cycle_power = np.column_stack([T_dst, I_dst * CR_dst * C_Ah])
    print(f'AVG current in a single DST cycle is: {np.mean(I_dst):.3f} CR')

    os.makedirs(out_dir, exist_ok=True)

    one_cycle = [
        pybamm.step.current(drive_cycle_power, termination=[V_termination]), # Discharge
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(drive_cycle_power, termination=[V_termination]), # Discharge
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(drive_cycle_power, termination=[V_termination]), # Discharge
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(drive_cycle_power, termination=[V_termination]), # Discharge
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(-I_ch, termination=[f'{V_max}V']),              # CC Charge 
        pybamm.step.voltage(V_max, termination=["0.05C"]),                   # CV Charge
        pybamm.step.rest(duration="1 minutes"), 
    ]
else:
    # ------------------------------------------------------------------
    # PROFILE: Standard CC-CV
    # Standard constant current discharge, constant current - constant voltage charge
    # ------------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    one_cycle = [
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(I_disch, termination=[f'{V_min}V']),               # CC Discharge
        pybamm.step.rest(duration="10 minutes"), 
        pybamm.step.current(-I_ch, termination=[f'{V_max}V']),              # CC Charge 
        pybamm.step.voltage(V_max, termination=["0.05C"]),                   # CV Charge
    ] #+ [ 
        # # Optional secondary micro-cycle (partial depth of discharge)
    #     pybamm.step.rest(duration="10 minutes"), 
    #     pybamm.step.current(I_app, termination=[f'{V_min + 0.5}V']),         # Partial CC Discharge
    #     pybamm.step.rest(duration="10 minutes"), 
    #     pybamm.step.current(-I_app, termination=[f'{V_max - 0.2}V']),        # CC Charge 
    #     pybamm.step.voltage(V_max - 0.2, termination=["0.05C"]),             # CV Charge
    # ]

# Construct the full experiment by repeating the defined cycle N times
# Termination stops the whole simulation if capacity drops below 75%
experiment = pybamm.Experiment(one_cycle * N, period=f"{period_s} seconds", termination='75% capacity')

# ==============================================================================
# 5. SIMULATION EXECUTION
# ==============================================================================

# Define the solver and precisely which variables to keep in memory (saves RAM)
solver = pybamm.IDAKLUSolver(output_variables=[
    "Voltage [V]", 
    "Current [A]", 
    "Loss of lithium inventory [%]",
    "X-averaged negative SEI thickness [m]", 
    "X-averaged cell temperature [C]",
    "X-averaged negative particle concentration", 
    "X-averaged positive particle concentration",
    "Total lithium lost [mol]",
])

sim = pybamm.Simulation(model, parameter_values=param, experiment=experiment, solver=solver)
print("Solving simulation (this may take a while)...")
solution = sim.solve()

# Quick visualization of the results
sim.plot([
    "Voltage [V]",
    "Current [A]",
    "X-averaged negative SEI thickness [m]",
    "Loss of lithium inventory [%]",
    "Total lithium lost [mol]",
    'X-averaged cell temperature [C]',
])

pybamm.plot_summary_variables(solution)

# ==============================================================================
# 6. DATA EXTRACTION & EXPORT
# ==============================================================================
if not SAVE:
    quit()

# Ensure the output directory exists before exporting files
os.makedirs(out_dir, exist_ok=True)

# PyBaMM groups data by "cycles" and "steps" (e.g., charge step, rest step).
# We must iterate through them to stitch continuous arrays for export.
steps_per_cycle = len(one_cycle)
n_steps = len(solution.cycles)
n_full_cycles = n_steps // steps_per_cycle
save_every_n = 1

# Extract global degradation trends
cap_all_cycles      = solution.summary_variables["Capacity [A.h]"]
cyclable_cap_cycles = solution.summary_variables["Cyclable lithium capacity [A.h]"]
LLI_cycles          = solution.summary_variables["Loss of lithium inventory [%]"]
LLI_cycles_mol          = solution.summary_variables['Total lithium lost [mol]']

print(f"Initial capacity: {cap_all_cycles[0]:.2f} A.h  |  "
      f"Final capacity: {cap_all_cycles[-1]:.2f} A.h | "
      f"SOH: {cap_all_cycles[-1]/cap_all_cycles[0]:.2f}")

summary_rows = []
cumulative_efc = 0.0

# Initialize summary with Cycle 0 (fresh state)
summary_rows.append({
    "Cycle": 0,
    "EFC": cumulative_efc,
    "LLI [%]": LLI_cycles[0],
    "LLI [mol]": LLI_cycles_mol[0],
    "Capacity [A.h]": cap_all_cycles[0],
    "Cyclable lithium capacity [A.h]": cyclable_cap_cycles[0],
})

for k in range(n_full_cycles):
    # Determine which PyBaMM "steps" belong to this macro-cycle 'k'
    idx0 = k * steps_per_cycle
    idxs = range(idx0, idx0 + steps_per_cycle)

    t_all, V_all, I_all, temp_all, soc_all = [], [], [], [], []
    lli_all, l_sei_all = [], []
    CP, CN = None, None
    t0 = 0 # Time offset to keep time continuous across steps within the cycle

    for j in idxs:
        sub = solution.cycles[j]

        # Extract raw variables from this step
        t       = np.ravel(sub["Time [s]"].entries)
        V       = np.ravel(sub["Voltage [V]"].entries)
        I       = np.ravel(sub["Current [A]"].entries)
        T       = np.ravel(sub["X-averaged cell temperature [C]"].entries)
        cp = sub["X-averaged positive particle concentration"].entries
        cn = sub["X-averaged negative particle concentration"].entries

        # Calculate dynamic SOC using our custom integrator
        soc = SOC_calculator(cp, cn, LLI_cycles[j])

        # Accumulate concentration matrices across sub-steps
        if CP is None:
            CP, CN = cp, cn
        else:
            CP = np.concatenate((CP, cp), axis=1)
            CN = np.concatenate((CN, cn), axis=1)

        # Stitch time to prevent overlaps or resets between steps
        t_rel = t - t[0] + t0
        t0 = t_rel[-1]

        t_all.append(t_rel)
        V_all.append(V)
        I_all.append(I)
        temp_all.append(T)
        soc_all.append(soc)

    # Flatten lists into contiguous numpy arrays
    t_all    = np.concatenate(t_all)
    V_all    = np.concatenate(V_all)
    I_all    = np.concatenate(I_all)
    temp_all = np.concatenate(temp_all)
    soc_all  = np.concatenate(soc_all)

    lli_mean   = float(np.mean(LLI_cycles[idx0:idx0 + steps_per_cycle]))
    cap_mean   = float(np.mean(cap_all_cycles[idx0:idx0 + steps_per_cycle]))
    cyc_cap_mean = float(np.mean(cyclable_cap_cycles[idx0:idx0 + steps_per_cycle]))
    LLI_cycles_mol_mean = float(np.mean(LLI_cycles_mol[idx0:idx0 + steps_per_cycle]))

    # Save per-cycle high-resolution CSV
    if (k + 1) % save_every_n == 0 or k == 0:
        df = pd.DataFrame({
            "Time [s]": t_all,
            "Current [A]": I_all,
            "Voltage [V]": V_all,
            "X-averaged cell temperature [C]": temp_all,
            "SOC [%]": soc_all,
        })
        df.to_csv(os.path.join(out_dir, f"cycle_{k+1:03d}.csv"), index=False)

        if save_concentrations:
            np.save(os.path.join(out_dir, f"cycle_{k+1:03d}_cp.npy"), CP)
            np.save(os.path.join(out_dir, f"cycle_{k+1:03d}_cn.npy"), CN)

    # Calculate Equivalent Full Cycles (EFC) based on total SOC throughput
    delta_efc = np.sum(np.abs(np.diff(soc_all))) / 100.0
    cumulative_efc += delta_efc

    # Average the summary variables across all steps in this cycle
    summary_rows.append({
        "Cycle": k + 1,
        "EFC": cumulative_efc,
        "LLI [mol]": LLI_cycles_mol_mean,
        "LLI [%]": lli_mean,
        "Capacity [A.h]": cap_mean,
        "Cyclable lithium capacity [A.h]": cyc_cap_mean,
    })

# Export degradation summary
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
print(f"Summary saved: {len(summary_rows)} cycles  |  final EFC = {cumulative_efc:.2f}")

# ==============================================================================
# 7. METADATA EXPORT
# ==============================================================================
# Save the model configuration to a JSON file for traceability
model_info = {
    "pm": str(pm),
    "model_name": str(model.name),
    "model_class": str(type(model).__name__),
    "options": {k: str(v) for k, v in model.options.items()},
    "parameter_citations": str(param["citations"]),
    "temperature": str(T_amb),
    "Ncycles": str(n_full_cycles),
    "Nominal capacity Ah": str(param["Nominal cell capacity [A.h]"]),
    "Initial capacity [A.h]": str(float(cap_all_cycles[0])),
    "CC charging/discharging C-rate": str(CR),
    "SEI kinetic rate constant [m.s-1]": str(param["SEI kinetic rate constant [m.s-1]"]),
    "DST profile": str(DST_profile),
    "DST CR": str(CR_dst) if DST_profile else "N/A",
    "save_concentrations": str(save_concentrations),
}

import json, re

with open(os.path.join(out_dir, "model_config.json"), "w") as f:
    json.dump(model_info, f, indent=4)

print(f"Saved {n_full_cycles} complete cycles to {out_dir}")

# ==============================================================================
# 8. UPDATE experiments.txt IN THE CHEMISTRY FOLDER
# ==============================================================================

def _exp_line(exp_name: str, cfg: dict) -> str:
    model   = cfg.get("model_class", "?")
    pm_name = cfg.get("pm", "?")
    T       = cfg.get("temperature", "?")
    n_cyc   = cfg.get("Ncycles", "?")
    cr      = cfg.get("CC charging/discharging C-rate", "?")
    dst     = cfg.get("DST profile", "False").lower() == "true"
    dst_cr  = cfg.get("DST CR", "N/A")
    conc    = cfg.get("save_concentrations", "?")
    profile = f"DST @ {dst_cr}CR" if dst else "CC-CV"
    conc_s  = "yes" if str(conc).lower() == "true" else "no"
    return (f"{exp_name}: {model} ({pm_name}) @ {T}°C  —  {n_cyc} cycles  —  "
            f"{profile} @ {cr}CR  —  concentrations: {conc_s}")

pm_dir = Path(dataset_root)
all_exp = sorted(
    [d for d in pm_dir.iterdir()
     if d.is_dir() and re.match(r"^exp\d+$", d.name)],
    key=lambda d: int(d.name[3:])
)
log_lines = []
for exp_dir in all_exp:
    cfg_path = exp_dir / "Plant" / "model_config.json"
    if not cfg_path.exists():
        continue
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    log_lines.append(_exp_line(exp_dir.name, cfg))

log_path = pm_dir / "experiments.txt"
log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print(f"experiments.txt updated → {log_path}")