import torch 
import torch.nn as nn 
import numpy as np

class MIONet(nn.Module): 

    
        
    def forward(self, coordinate, input1, input2): # Process each input stream 
        
        out1 = self.branch1(input1) 
        out2 = self.branch2(input2)
        out_trunk = self.trunk(coordinate) 
        # Concatenate outputs from both branches 
        dot_product = torch.mul(torch.mul(out1,out2),out_trunk)
        output = torch.sum(dot_product,1) 
        return output
    
    def predict(self, coordinate, input1, input2): # Process each input stream 
        
        out1 = self.branch1(input1) 
        out2 = self.branch2(input2)
        out_trunk = self.trunk(coordinate) 
        # Concatenate outputs from both branches 
        # dot_product = torch.mul(torch.mul(out1,out2),out_trunk)
        dot_product = out1*out2*out_trunk
        output = torch.sum(dot_product,1) 
        return output

import numpy as np
class Model():
    def __init__(self,NN_model, b1, n, t_tr = 20.0, C_ah = 5.0, Ds_func=None, Ds_ref=None):
        """
        :param NN_model: Trained MIONet model
        :param b1: # sensor points in branch 1
        :param n: # of states (discretization points in the particle = dim of teh output of the model)
        :param t_tr: Time scaling factor --> TIME IS NORMALIZED BY THIS FACTOR IN THE TRAINED MODEL. If you retrain a model then remove it since in the latest version it has been removed
        :param C_ah: Nominal cell capacity [A.h] --> NORMALIZE CURRENT
        :param Ds_func: callable (T [K]) -> Ds [m2/s]; used for Fourier-number rescaling at off-reference temperatures
        :param Ds_ref: Ds value at the training reference temperature (298.15 K)
        """

        self.network = NN_model
        self.sensor_pts = b1 ## Depends on the trained model (b1 in training.py) --> = 31 for saved models
        self.N = n
        self.t_tr = t_tr
        self.C_ah = C_ah
        self.t = torch.tensor(np.ones([self.N,1]),dtype=torch.float32)/t_tr # In the saved model the time was scaled by 10. If you retrain a model then remove it since in the latest version it has been removed
        self.ksi = torch.tensor(np.linspace(0,1,self.N)[:,None],dtype=torch.float32)
        self.Ds_func = Ds_func  # callable: T [K] -> Ds [m2/s]
        self.Ds_ref  = Ds_ref   # Ds at 298.15 K (training reference)

    def predict(self, Cs_0, dT, I, T=None):
        # Fourier-number rescaling: the SPM diffusion PDE scales as Ds/Rs².
        # The network was trained with Ds at 298.15 K.  At temperature T [K]
        # we scale the effective timestep so the network sees the same
        # dimensionless problem: dT_eff = dT * Ds(T) / Ds_ref.
        if T is not None and self.Ds_func is not None and self.Ds_ref is not None:
            dT = dT * self.Ds_func(T) / self.Ds_ref

        if self.N != self.sensor_pts:
            Cs_0 = np.interp(np.linspace(0,1,self.sensor_pts), np.linspace(0,1,self.N), Cs_0)

        cs_0 =torch.tensor(Cs_0,dtype=torch.float32)
        i = torch.tensor(np.array([[I]]),dtype=torch.float32)/self.C_ah

        t_ksi = torch.cat((self.t*dT,self.ksi),1)
        y = self.network.predict(t_ksi,cs_0, i)

        return y.detach().numpy()

def load_model(RUN_DIR, N_states = 10):
    import json
    #################### MIONet prediction ##################### 
    # CKPT_PATH = RUN_DIR / "model_state_dict" / "best.pt"
    CKPT_PATH = RUN_DIR / "checkpoints" / "best.pt"
    CONFIG_PATH = RUN_DIR / "config.json"

    DEVICE = "cpu"

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")

    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    mionet = ckpt["model"]
    mionet.eval()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    b1        = cfg["config_dict"]["b1_dim"]
    b2        = cfg["config_dict"]["b2_dim"]
    T_tr      = cfg["config_dict"]["t_tr"]
    electrode = cfg["config_dict"].get("electrode", None)
    param_set = cfg["config_dict"].get("param_set", "Mohtat2020")

    # Build Fourier-number rescaling helpers from the same PyBaMM parameter set
    # used during training so that predict() can correct for off-reference temperatures.
    Ds_func = None
    Ds_ref  = None
    if electrode is not None:
        try:
            import pybamm
            param = pybamm.ParameterValues(param_set)
            _Diff = param[f"{electrode} electrode diffusivity [m2.s-1]"]
            # PyBaMM returns expression tree nodes (e.g. Multiplication), not scalars.
            # Use .evaluate() to reduce them to floats; .value only works on pybamm.Scalar.
            _Ds_ref = float(_Diff(0.5, 298.15).evaluate())
            _fn = lambda T, _f=_Diff: float(_f(0.5, float(T)).evaluate())
            _fn(310.0)  # smoke-test at an off-reference temperature before committing
            Ds_func = _fn
            Ds_ref  = _Ds_ref
        except Exception:
            pass  # graceful fallback: no rescaling if pybamm unavailable

    model = Model(mionet, b1=b1, n=N_states, t_tr=T_tr, C_ah=5.0,
                  Ds_func=Ds_func, Ds_ref=Ds_ref)

    return model

if __name__ == "__main__":
    # b1 = 11
    # b2 = 1
    # t = 2
    # model = MIONet(branch1_dim=b1, branch2_dim=b2, trunk_dim = t, hidden_dim=20, number_of_hidden_layers=2) # Initialize the model 
    # y = torch.randn(1,1,1)
    # x1 = torch.randn(1,b1)
    # x2 = torch.randn(1,b2)

    # out = model(y, y, x1, x2)
    from pathlib import Path
    RUN_DIR = Path(r"C:\Users\alexa\OneDrive - Politecnico di Milano\Desktop\Batteries\Python codes\SurrogateModel\runs\Positive_004")  
    ##SET the 'global' path ... otherwise will not work
    model = load_model(RUN_DIR, N_states=10)