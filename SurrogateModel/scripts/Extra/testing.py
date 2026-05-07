"""
This script compares the solution of a trained MIONet to a PyBaMM reference solution under a constant current profile. It is intended for evaluating the performance of MIONet models.

Key points:
- The MIONet predicts the system's state recursively, step by step, as it was trained for short time intervals. This is well-suited for applications such as observers, where the space formulation is essential.
- While MIONet evaluation may appear slower than a single PyBaMM simulation over the entire time horizon, this is because MIONet advances recursively (mimicking real observer operation), whereas PyBaMM computes the solution for the full interval in one call. 
- If PyBaMM were used recursively in the same way as MIONet, it would be significantly slower.

This evaluation approach reflects the intended deployment scenario of MIONet in embedded model-based observers.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pybamm
import numpy as np
import matplotlib.pyplot as plt
import utils 

plt.close('all')

import torch 
from pathlib import Path
import json
import srcs

n = 1                # number of cycles
CR = 1                # C-rate
period_s = 20          # experiment sampling period [s]
param = pybamm.ParameterValues("Mohtat2020")
# x0, x100, y0, y100 = SOC_test(param)
C_Ah = param["Nominal cell capacity [A.h]"]
I_app = C_Ah * CR  # [A]
param.set_initial_stoichiometries(0.1)

# One cycle definition (edit limits as you like)
one_cycle = [
    f"Charge at {I_app} A until 4.2 V",
    "Hold at 4.2 V until 0.05 C",
    "Rest for 1 minutes",
    f"Discharge at {I_app} A until 3.0 V",
    "Rest for 1 minutes",
]

experiment = pybamm.Experiment(one_cycle * n, period=f"{period_s} seconds")

N = 31 # Number of states
var_pts = {
"x_n": 10,  # negative electrode
"x_s": 10,  # separator
"x_p": 10,  # positive electrode
"r_n": N,  # negative particle
"r_p": N,  # positive particle
}

# SPM model and simulation
model = pybamm.lithium_ion.SPM()
sim = pybamm.Simulation(model, parameter_values=param, var_pts = var_pts, experiment = experiment)
solution = sim.solve()

# Extract results
time = solution["Time [s]"].entries
r = np.linspace(0,1,N)

# Negative and positive particle concentrations
# cs_pos =  np.mean(solution["Positive particle concentration"].entries[:,:,:],axis=1)
cs =  np.mean(solution["Negative particle concentration"].entries[:,:,:],axis=1)
current = solution["Current [A]"].entries
# --- Plotting ---
fig, axs = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
i = 0
pcm0 = axs[i].pcolormesh(time/60, r, cs, cmap='viridis')
axs[i].set_title("Negative Particle Concentration: REFERENCE")
axs[i].set_xlabel("Time (min)")
axs[i].set_ylabel("Particle Radius (-)")
fig.colorbar(pcm0, ax=axs[i], label="Concentration [-]")

# i,j = 0,1
# pcm1 = axs[i,j].pcolormesh(time/60, r, cs_pos, cmap='viridis')
# axs[i,j].set_title("Positive Particle Concentration: REFERENCE")
# axs[i,j].set_xlabel("Time (min)")
# fig.colorbar(pcm1, ax=axs[i,j], label="Concentration [-]")

plt.tight_layout()
# plt.show()

##################### MIONet prediction #####################
# RUN_DIR = Path(r"runs\Negative_039")  
# CKPT_PATH = RUN_DIR / "checkpoints" / "best.pt"
# CONFIG_PATH = RUN_DIR / "config.json"

# DEVICE = "cpu"

# if not CKPT_PATH.exists():
#     raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")
# if not CONFIG_PATH.exists():
#     raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")

# ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)

# mionet = ckpt["model"]
# mionet.to(DEVICE)

# with open(CONFIG_PATH, "r", encoding="utf-8") as f:
#     cfg = json.load(f)

# b1 = cfg["config_dict"]["b1_dim"]
# b2 = cfg["config_dict"]["b2_dim"]
# T_tr = cfg["config_dict"]["t_tr"]

# spm_model = srcs.model.Model(mionet, b1 = b1, n = N, t_tr=T_tr, C_ah = 5.0) # Initialize the PINN wrapper for MIONet
RUN_DIR = Path(r"runs\Negative_039")  
spm_model = srcs.model_old.load_model(RUN_DIR, N_states = N) # Load the trained MIONet model for the negative electrode

def F(cs_k, dT, I):
    x = cs_k - cs_k[0] ## Remove the constant part of the concentration profile
    x_pred = spm_model.predict(x,dT,I) + cs_k[0]
    return x_pred

from tqdm import tqdm

c = np.zeros((N,))
c[:N] = cs[0,0]
y = []; y.append(c)

for j in tqdm(range(len(time)-1), desc="Recursive MIONet prediction"):
    
    dT = time[j+1]-time[j]

    c_p = F(c, dT, current[j])
    y.append(c_p)
    c = c_p

y = np.array(y).T

i = 1
pcm2 = axs[i].pcolormesh(time/60, r, y, cmap='viridis')
axs[i].set_title("Negative Particle Concentration: MIONet")
axs[i].set_xlabel("Time (min)")
axs[i].set_ylabel("Particle Radius (-)")
fig.colorbar(pcm2, ax=axs[i], label="Concentration [-]")

i = 2
pcm0 = axs[i].pcolormesh(time/60, r, cs-y, cmap='viridis')
axs[i].set_title("Negative Particle Concentration: REFERENCE")
axs[i].set_xlabel("Time (min)")
axs[i].set_ylabel("Particle Radius (-)")
fig.colorbar(pcm0, ax=axs[i], label="Concentration [-]")

plt.show()
plt.tight_layout()

## MIONet's prediction error
if y.shape == cs.shape:
    # error 
    rmse = np.sqrt(np.mean((cs - y) ** 2))
    print(f"Prediction error {rmse:.1e} (rmse)")
