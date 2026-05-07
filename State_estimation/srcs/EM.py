import numpy as np
import pybamm
from scipy.interpolate import interp1d
import pandas as pd
import matplotlib.pyplot as plt

font_lab = {'family':'serif','color':'black','size':12}
font_tit = {'family':'serif','color':'black','size':14}

def set_interp(path):
    df = pd.read_csv(path)
    lli  = df["LLI [%]"].to_numpy(dtype=float)
    x0   = df["x0"].to_numpy(dtype=float)
    x100 = df["x100"].to_numpy(dtype=float)
    y0   = df["y0"].to_numpy(dtype=float)
    y100 = df["y100"].to_numpy(dtype=float)

    order = np.argsort(lli)
    lli, x0, x100, y0, y100 = lli[order], x0[order], x100[order], y0[order], y100[order]

    def make_interp(y):
        return interp1d(lli, y, kind="linear", bounds_error=False, fill_value='extrapolate')

    return make_interp(x0), make_interp(x100), make_interp(y0), make_interp(y100)

SEI_DEFAULTS = dict(
    j_0_sei   = 2e-6,
    alpha_sei = 0.5,
    U_sei_eq  = 0.4,
    M_sei     = 0.074,
)

_STOICH_FILE_MAP = {
    'OKane2022'  : 'stoich_limits_vs_lli_OKane2022.csv',
    'Mohtat2020' : 'stoich_limits_vs_lli_mohtat2020.csv',
    'Ai2020'     : 'stoich_limits_vs_lli_Ai2020.csv',
    'Marquis2019': 'stoich_limits_vs_lli_Marquis2019.csv',
}

class em():

    def __init__(self, param, N, model_p=None, model_n=None, T=None, pm=None):
        self.param = param
        self.C = param['Nominal cell capacity [A.h]']
        self.F = param['Faraday constant [C.mol-1]']
        self.N = N
        self.T = T + 273.15 if T is not None else 298
        if self.T > 400: self.T -= 273.15
        
        import warnings
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent
        pm = pm if pm in _STOICH_FILE_MAP else 'OKane2022'
        file_path = project_root / "Data" / "Parameters" / _STOICH_FILE_MAP[pm]

        f_x0, f_x100, f_y0, f_y100 = set_interp(str(file_path))

        self.f_x0, self.f_x100 = f_x0, f_x100
        self.f_y0, self.f_y100 = f_y0, f_y100
        self.x0, self.x100 = f_x0(0.0), f_x100(0.0)
        self.y0, self.y100 = f_y0(0.0), f_y100(0.0)

        epsilon_n = param['Negative electrode active material volume fraction']
        Rs_n = param['Negative particle radius [m]']
        a_n = 3 * epsilon_n / Rs_n
        L_n = param['Negative electrode thickness [m]']
        self.L_n = L_n
        self.csn_max = param['Maximum concentration in negative electrode [mol.m-3]']

        epsilon_p = param['Positive electrode active material volume fraction']
        Rs_p = param['Positive particle radius [m]']
        a_p = 3 * epsilon_p / Rs_p
        L_p = param['Positive electrode thickness [m]']
        self.L_p = L_p
        self.csp_max = param['Maximum concentration in positive electrode [mol.m-3]']

        W = self.param['Electrode width [m]']
        H = self.param['Electrode height [m]']
        self.electrode_area = W * H
        self.A_eq_n = W * H * a_n * L_n * param['Number of electrodes connected in parallel to make a cell']
        self.A_eq_p = W * H * a_p * L_p * param['Number of electrodes connected in parallel to make a cell']

        self.model_p = model_p
        self.model_n = model_n

        self.L0_sei = param["Initial SEI thickness [m]"]
        tot_li_n = W * H * L_n * epsilon_n * self.param['Initial concentration in negative electrode [mol.m-3]']
        tot_li_p = W * H * L_p * epsilon_p * self.param['Initial concentration in positive electrode [mol.m-3]']
        self.tot_li_init = tot_li_n + tot_li_p
        
        useful_cathode = abs(f_y100(0.0) - f_y0(0.0)) * L_p * epsilon_p * self.csp_max * W * H
        useful_anode   = abs(f_x100(0.0) - f_x0(0.0)) * L_n * epsilon_n * self.csn_max * W * H
        self.useful_li_init = min(useful_cathode, useful_anode)

        self.p   = pybamm.LithiumIonParameters()
        self.c_e = self.param['Initial concentration in electrolyte [mol.m-3]']
        self.Re  = self.electrolyte_res(self.T)

        self.R_sei = 0
        self.lli   = 0
        self.L_sei = 0

        self.OCP_neg    = param['Negative electrode OCP [V]']
        self.OCP_pos    = param['Positive electrode OCP [V]']
        self.dUdT_pos_f = param.get('Positive electrode OCP entropic change [V.K-1]')
        self.dUdT_neg_f = param.get('Negative electrode OCP entropic change [V.K-1]')
        self.j0_neg_f   = param['Negative electrode exchange-current density [A.m-2]']
        self.j0_pos_f   = param['Positive electrode exchange-current density [A.m-2]']
        self.j0_sei     = param['SEI reaction exchange current density [A.m-2]']
        self.E_sei      = param['SEI growth activation energy [J.mol-1]']

    def update_stoichiometry(self, lli):
        lli = np.clip(lli, 0, 40)
        self.x0, self.x100 = self.f_x0(lli), self.f_x100(lli)
        self.y0, self.y100 = self.f_y0(lli), self.f_y100(lli)

    def from_L_to_LLI(self, L):
        V_sei = self.A_eq_n * (L)
        return V_sei / self.param['SEI partial molar volume [m3.mol-1]'] * self.param['Ratio of lithium moles to SEI moles']
    
    def from_L_to_LLI_Ah(self, L):
        V_sei = self.A_eq_n * (L - self.L0_sei)
        n_li_sei = V_sei / self.param['SEI partial molar volume [m3.mol-1]'] * self.param['Ratio of lithium moles to SEI moles']
        return n_li_sei * self.F / 3600

    def from_L_to_LLI_pct(self, L):
        V_sei = self.A_eq_n * (L - self.L0_sei)
        n_li_sei = V_sei / self.param['SEI partial molar volume [m3.mol-1]'] * self.param['Ratio of lithium moles to SEI moles']
        return n_li_sei / self.tot_li_init * 100

    def from_LLI_to_L(self, lli_mol):
        n_li_sei = lli_mol
        V_sei = n_li_sei * self.param['SEI partial molar volume [m3.mol-1]'] / self.param['Ratio of lithium moles to SEI moles']
        return V_sei / self.A_eq_n + self.L0_sei

    def electrolyte_res(self, T=298):
        kappa = float(self.param.evaluate(self.p.kappa_e(self.c_e, T)))
        b = 1.15
        eps_n, eps_s, eps_p = self.param["Negative electrode porosity"], self.param["Separator porosity"], self.param["Positive electrode porosity"]
        kappa_n, kappa_s, kappa_p = kappa * eps_n**b, kappa * eps_s**b, kappa * eps_p**b
        A = self.param['Electrode width [m]'] * self.param['Electrode height [m]']
        return self.L_n / (kappa_n * A) + self.param['Separator thickness [m]'] / (kappa_s * A) + self.L_p / (kappa_p * A)

    def sei_res(self, L_sei):
        return self.param['SEI resistivity [Ohm.m]'] * (L_sei - self.L0_sei)

    @staticmethod
    def _pybamm_eval(fn, sto):
        """Call a PyBaMM parameter callable element-wise; returns float or ndarray."""
        sto = np.asarray(sto)
        scalar = sto.ndim == 0 or sto.size == 1
        vals = sto.flatten() if not scalar else np.array([float(sto.flat[0])])
        out = np.empty(len(vals))
        for i, s in enumerate(vals):
            r = fn(float(s))
            if hasattr(r, 'evaluate'):
                out[i] = float(np.asarray(r.evaluate()).flat[0])
            elif hasattr(r, 'full'):
                out[i] = float(r.full().flat[0])
            else:
                out[i] = float(r)
        return float(out[0]) if scalar else out.reshape(sto.shape)

    def avg_conc(self, POS, NEG):
        POS, NEG = np.asarray(POS), np.asarray(NEG)
        if POS.ndim == 1: POS = POS[:, None]
        if NEG.ndim == 1: NEG = NEG[:, None]

        N = POS.shape[0]
        r = np.linspace(0.0, 1.0, N)
        dr = r[1] - r[0] if N > 1 else 1.0

        w = 3.0 * r**2 * dr
        w[0] *= 0.5; w[-1] *= 0.5
        w = w[:, None]

        pos_avg, neg_avg = np.sum(w * POS, axis=0), np.sum(w * NEG, axis=0)
        if pos_avg.size == 1: return float(pos_avg[0]), float(neg_avg[0])
        return pos_avg, neg_avg

    def compute_li_conservation(self, cs_pos, cs_neg, method='avg'):
        W, H = self.param['Electrode width [m]'], self.param['Electrode height [m]']
        A_n = self.param['Negative electrode active material volume fraction'] * W * H
        A_p = self.param['Positive electrode active material volume fraction'] * W * H
        pos_avg, neg_avg = self.avg_conc(cs_pos, cs_neg)
        return A_p * self.L_p * pos_avg * self.csp_max + A_n * self.L_n * neg_avg * self.csn_max
    
    def available_li_amount(self, lli=0):
        """Moles of lithium available in the cell at a given LLI [%]."""
        epsilon_p = self.param['Positive electrode active material volume fraction']
        Rs_p = self.param['Positive particle radius [m]']
        a_p = 3 * epsilon_p / Rs_p
        L_p = self.param['Positive electrode thickness [m]']
        csp_max = self.param['Maximum concentration in positive electrode [mol.m-3]']
        W = self.param['Electrode width [m]']
        H = self.param['Electrode height [m]']
        A = W * H
        epsilon_n = self.param['Negative electrode active material volume fraction']
        Rs_n = self.param['Negative particle radius [m]']
        a_n = 3 * epsilon_n / Rs_n
        L_n = self.param['Negative electrode thickness [m]']
        csn_max = self.param['Maximum concentration in negative electrode [mol.m-3]']
        Y0 = self.f_y0(lli)
        X0 = self.f_x0(lli)
        return A * L_p * epsilon_p * csp_max * Y0 + A * L_n * epsilon_n * csn_max * X0

    def Voltage(self, POS, NEG, i_cell, LLI=None, L_sei=None, T=None):
        if L_sei is not None:
            self.R_sei = self.sei_res(L_sei)
        if T is not None:
            if T < 150: T += 273.15
            if abs(T - self.T) > 1:
                self.T, self.Re = T, self.electrolyte_res(T)

        R, F = self.param['Ideal gas constant [J.K-1.mol-1]'], self.param['Faraday constant [C.mol-1]']

        cs_p_surf = np.clip(POS[-1] * self.csp_max, 1e-6 * self.csp_max, (1 - 1e-6) * self.csp_max)
        cs_n_surf = np.clip(NEG[-1] * self.csn_max, 1e-6 * self.csn_max, (1 - 1e-6) * self.csn_max)

        j0_p = np.asarray(self.j0_pos_f(self.c_e, cs_p_surf, self.csp_max, self.T).evaluate()).squeeze()
        j0_n = np.asarray(self.j0_neg_f(self.c_e, cs_n_surf, self.csn_max, self.T).evaluate()).squeeze()

        j_n, j_p = i_cell / self.A_eq_n, -i_cell / self.A_eq_p
        eta_neg = 2 * R * self.T / F * np.arcsinh(j_n / (2 * j0_n))
        eta_pos = 2 * R * self.T / F * np.arcsinh(j_p / (2 * j0_p))

        dUdT_p = self._pybamm_eval(self.dUdT_pos_f, POS[-1]) if callable(self.dUdT_pos_f) else 0.0
        dUdT_n = self._pybamm_eval(self.dUdT_neg_f, NEG[-1]) if callable(self.dUdT_neg_f) else 0.0

        Up = self._pybamm_eval(self.OCP_pos, POS[-1]) + dUdT_p * (self.T - 298.13)
        Un = self._pybamm_eval(self.OCP_neg, NEG[-1]) + dUdT_n * (self.T - 298.13)

        return (Up - Un) - eta_neg + eta_pos - (self.R_sei * j_n) - (self.Re * i_cell)

    def SOC_calculator(self, y, lli=None):
        if isinstance(y, (list, tuple)):
            POS, NEG = y[0].reshape(-1, 1), y[1].reshape(-1, 1)
        else:
            y = np.asarray(y)
            POS, NEG = y[:self.N].reshape(-1, 1), y[self.N:].reshape(-1, 1)

        if lli is not None: self.update_stoichiometry(lli)
        pos_avg, neg_avg = self.avg_conc(POS, NEG)
        return ((pos_avg - self.y0) / (self.y100 - self.y0) + (neg_avg - self.x0) / (self.x100 - self.x0)) / 2 * 100

    def F_inner(self, cs_k, dt, I, T):
        x_pos, x_neg = cs_k[:self.N] - cs_k[0], cs_k[self.N:] - cs_k[self.N]
        x_pos_1 = self.model_p.predict(x_pos, dt, I, T=T) + cs_k[0]
        x_neg_1 = self.model_n.predict(x_neg, dt, I, T=T) + cs_k[self.N]
        
        # --- FilterPy Fix: Strip PyBaMM Vectors natively ---
        if hasattr(x_pos_1, 'entries'): x_pos_1 = x_pos_1.entries
        if hasattr(x_neg_1, 'entries'): x_neg_1 = x_neg_1.entries
        return np.concatenate((np.asarray(x_pos_1).flatten(), np.asarray(x_neg_1).flatten())).astype(float)

    def H_inner(self, cs_k, I, l_sei, T=None):
        l_sei_m = l_sei * 1e-9
        x_pos, x_neg = cs_k[:self.N], cs_k[self.N:]
        
        U = self.Voltage(x_pos, x_neg, I, L_sei=l_sei_m, T=T)
        n_li_tot = self.compute_li_conservation(x_pos, x_neg, method='avg') + self.from_L_to_LLI(l_sei_m)
        
        # --- FilterPy Fix: Strip PyBaMM Vectors natively ---
        if hasattr(U, 'entries'): U = U.entries
        if hasattr(n_li_tot, 'entries'): n_li_tot = n_li_tot.entries
        return np.array([float(np.ravel(U)[0]), float(np.ravel(n_li_tot)[0])], dtype=float)

    def SEI_growth_step(self, L_sei):
        cs_neg_surf = np.clip(self.conc_buffer[-1, :] * self.csn_max, 0.001 * self.csn_max, 0.999 * self.csn_max)
        j0_n = np.asarray(self.param['Negative electrode exchange-current density [A.m-2]'](
            self.param['Initial concentration in electrolyte [mol.m-3]'], cs_neg_surf, self.csn_max, np.mean(self.Temp_buffer)
        ).evaluate()).squeeze()

        j_n_arr = self.curr_buffer / self.A_eq_n
        R_F = self.param['Ideal gas constant [J.K-1.mol-1]'] / self.param['Faraday constant [C.mol-1]']
        eta_sei = self.OCP_neg(self.conc_buffer[-1, :]) + (2.0 * R_F * np.mean(self.Temp_buffer)) * np.arcsinh(j_n_arr / (2.0 * j0_n))
        
        if hasattr(eta_sei, 'full'): eta_sei = eta_sei.full().flatten()

        R = R_F * self.F  # ideal gas constant [J.mol-1.K-1]
        L = [L_sei * 1e-9]
        for idx, dt in enumerate(self.dt_buffer):
            T_k = self.Temp_buffer[idx]
            Delta_V_sei = eta_sei[idx] - j_n_arr[idx] * L[-1] * self.param['SEI resistivity [Ohm.m]'] - SEI_DEFAULTS['U_sei_eq']
            j_sei = self.j0_sei * np.exp((-SEI_DEFAULTS['alpha_sei'] * Delta_V_sei) / (R_F * T_k))
            arrhenius = np.exp(self.E_sei / R * (1 / 298 - 1 / T_k))
            j_sei *= arrhenius
            L.append(L[-1] + (self.param['SEI partial molar volume [m3.mol-1]'] * j_sei / self.F / self.param['Ratio of lithium moles to SEI moles']) * dt)

        return L[-1] * 1e9 

    def F_outer(self, x, _dt): return self.SEI_growth_step(x[0])
    def H_outer(self, x): return np.array([self.tot_li_init - self.from_L_to_LLI(x[0]*1e-9)])
    def extract_cycle_summary(self, dt_buffer, conc_arr, curr_buffer, Temp_arr):
        self.conc_buffer, self.curr_buffer, self.dt_buffer, self.Temp_buffer = conc_arr, curr_buffer, dt_buffer, Temp_arr