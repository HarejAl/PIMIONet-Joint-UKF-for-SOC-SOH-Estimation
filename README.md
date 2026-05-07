# PIMIONet Joint UKF for SOC/SOH Estimation

A framework for joint estimation of **State of Charge (SOC)** and **State of Health (SOH)** in lithium-ion batteries. It combines a physics-informed neural operator (MIONet) with a dual Unscented Kalman Filter (UKF) running on either an Equivalent Circuit Model (ECM) or a full Electrochemical Model (EM).

## Overview

Battery management systems need accurate, real-time estimates of both SOC (remaining charge) and SOH (capacity fade). This work addresses the joint estimation problem by:

1. **Replacing** the expensive PDE solver inside the electrochemical model with a fast neural surrogate (MIONet) that learns solid-particle diffusion.
2. **Coupling** an inner UKF (timestep-level SOC tracking) with an outer UKF (cycle-level SOH/LLI tracking) in a dual-loop architecture.
3. **Adapting** the voltage model on-the-fly as the cell degrades by updating stoichiometric limits from pre-computed lookup tables.

The result is a computationally tractable estimator that retains electrochemical interpretability and produces calibrated uncertainty bounds.

---

## Repository Structure

```
.
├── SurrogateModel/                  # MIONet training pipeline
│   ├── srcs/
│   │   ├── model.py                 # MIONet architecture (PyTorch)
│   │   ├── prepData.py              # PDE data generation (GRF initial conditions)
│   │   ├── training.py              # Physics-informed trainer
│   │   └── trainingTracker.py       # Logging, checkpointing, loss plots
│   ├── scripts/
│   │   ├── Training.py              # Training entry point
│   │   └── PlotLoss.py              # Loss curve visualization
│   └── runs/Mohtat2020/             # Trained checkpoints (positive & negative electrodes)
│
├── State_estimation/                # Joint UKF estimation pipeline
│   ├── srcs/
│   │   ├── model.py                 # MIONet inference wrapper + model loader
│   │   ├── ECM.py                   # Equivalent Circuit Model (1D and 2D with temp)
│   │   ├── EM.py                    # Electrochemical Model (PyBaMM wrapper + MIONet)
│   │   └── utils.py                 # Data loading, SOH fitting, metrics, BatteryTracker
│   ├── Notebooks/
│   │   ├── em_joint_ukf_lli.ipynb   # Joint UKF with EM model
│   │   ├── ecm_joint_ukf_lli.ipynb  # Joint UKF with ECM model (lighter)
│   │   └── post_processing.ipynb    # Results analysis
│   ├── Plant/
│   │   └── main.py                  # PyBaMM-based battery degradation simulator
│   ├── Data/
│   │   ├── Parameters/              # ECM lookup tables, stoichiometry limits vs LLI
│   │   └── Simulate_cycles/         # Simulated cycle CSVs and concentration arrays
│   ├── PostProcessing/
│   │   └── Plotting.py              # Diagnostics and summary plots
│   └── run_all.py                   # Batch notebook runner (parallel execution)
│
└── outputs/                         # Estimation results (CSVs, figures)
```

---

## Method

### MIONet Surrogate Model

MIONet is a multi-input neural operator that approximates the solution to the solid-phase diffusion PDE inside each electrode particle:

```
∂cs/∂t = (1/Fo) * (1/r²) ∂/∂r (r² ∂cs/∂r)
```

**Architecture:**
- **Branch 1** — encodes the initial concentration profile `cs(r, t=0)` (31 sensors)
- **Branch 2** — encodes the applied current `I` (Neumann boundary condition)
- **Trunk** — encodes the query point `(r, t)`
- Output: `cs(r, t) = Σ branch1_i · branch2_i · trunk_i`

**Physics-informed loss:**

```
L = w_pde * L_pde  +  w_ic * L_ic  +  w_bc * (L_bc1 + L_bc2)  +  w_dd * L_dd
```

Separate models are trained for the positive and negative electrodes using the Mohtat2020 parameter set.

### Joint UKF Architecture

Two nested filters run at different frequencies:

| Filter | Frequency | States | Observation |
|--------|-----------|--------|-------------|
| Inner UKF | Every timestep | SOC, RC-circuit voltages (ECM) or particle concentrations (EM) | Terminal voltage |
| Outer UKF | Every cycle | SOH, LLI, SEI thickness | Cumulative lithium loss |

As LLI increases, the stoichiometric windows `(x0, x100, y0, y100)` are updated from pre-computed lookup tables, keeping voltage–SOC mapping accurate over the cell's lifetime.

### Models

| Model | Accuracy | Memory | Best for |
|-------|----------|--------|---------|
| ECM | Moderate | ~200 MB | Fast deployment, ECU-grade |
| EM + MIONet | High | ~2–4 GB | Research, physics interpretability |

---

## Getting Started

### Dependencies

- Python >= 3.9
- PyTorch
- PyBaMM
- NumPy, SciPy, Matplotlib
- Jupyter / nbconvert

Install with:

```bash
pip install torch pybamm numpy scipy matplotlib jupyter nbconvert
```

### 1. Train the Surrogate Model

```bash
cd SurrogateModel
python scripts/Training.py
```

Checkpoints are saved to `runs/Mohtat2020/Positive/` and `runs/Mohtat2020/Negative/`.

### 2. Generate Synthetic Battery Data

```bash
cd State_estimation/Plant
python main.py
```

This runs a PyBaMM degradation simulation and writes per-cycle CSVs and concentration arrays to `Data/Simulate_cycles/Mohtat2020/exp1/`.

### 3. Run State Estimation

**Single notebook (interactive):**

Open and run one of the notebooks in `State_estimation/Notebooks/`:
- `em_joint_ukf_lli.ipynb` — EM-based joint UKF
- `ecm_joint_ukf_lli.ipynb` — ECM-based joint UKF

**Batch execution:**

```bash
cd State_estimation
python run_all.py
```

Runs both notebook types in parallel across all experiments (6 workers by default) and saves results to `outputs/`.

### 4. Post-Processing

Open `State_estimation/Notebooks/post_processing.ipynb` or run `State_estimation/PostProcessing/Plotting.py` to generate summary figures and compute metrics (RMSE, coverage-width criterion).

---

## Key Classes & Functions

| Symbol | File | Description |
|--------|------|-------------|
| `MIONet` | `SurrogateModel/srcs/model.py` | Neural operator architecture |
| `Trainer` | `SurrogateModel/srcs/training.py` | Physics-informed training loop |
| `Model` | `State_estimation/srcs/model.py` | MIONet inference wrapper with Fourier rescaling |
| `em` | `State_estimation/srcs/EM.py` | Electrochemical model with PyBaMM + MIONet |
| `ecm` / `ecm_T` | `State_estimation/srcs/ECM.py` | 1D / temperature-dependent ECM |
| `BatteryTracker` | `State_estimation/srcs/utils.py` | Accumulates SOH estimates across cycles |
| `soh_fitting` | `State_estimation/srcs/utils.py` | Weighted least-squares SOH from delta-SOC |
| `compute_cwc` | `State_estimation/srcs/utils.py` | Coverage-width-based uncertainty metric |

---

## Data Format

**Cycle CSV columns:** `time, voltage, current, temperature, SOC_true, ...`

**Concentration arrays:** `cycle_NNN_cp.npy` / `cycle_NNN_cn.npy` — shape `(n_timesteps, n_radial_points)` for positive / negative electrodes.

**ECM lookup tables:** `lookuptables_ECM_Mohtat2020.mat` — MATLAB matrix with OCV, R0, R1, C1 indexed by temperature × SOC.

**Stoichiometry tables:** `stoich_limits_vs_lli_*.csv` — maps cumulative LLI to `(x0, x100, y0, y100)`.

---

## Parameter Set

All models use the **Mohtat2020** parameter set from PyBaMM, which describes a graphite | NMC cell with SEI growth as the primary aging mechanism.

---

## Citation

If you use this code, please cite the associated publication (add reference here).

---

## License

MIT License — see [LICENSE](LICENSE) for details.
