import numpy as np 
from torch.utils.data import DataLoader, TensorDataset
import torch
from scipy.ndimage import gaussian_filter
from dataclasses import dataclass, field
from typing import List
import pybamm

def generate_grf(n, scale_length=0.2, L = 1):
    dL = L / max((n-1),1)
    SL = scale_length/dL # normalised scale length
    noise = np.random.normal(0, 1, (n,))
    grf = gaussian_filter(noise, sigma=SL)

    # Normalize the GRF
    if n > 1:
        grf -= np.mean(grf)
        grf /= np.std(grf)*2

    return grf 

## Configurates the model and training process
@dataclass
class Config:
    electrode: str = "Positive"
    param_set: str = "Mohtat2020"
    b1_dim: int = 31
    b2_dim: int = 1
    hidden_dim: int = 50
    num_hidden_layers: int = 4

    Ny_pde: int = 10_000
    Ny_bc: int = 100
    Ny_ic: int = 100

    N_pde: int = 100
    N_bc: int = 100
    N_ic: int = 100

    num_batches: int = 10

    scale_length1: List[float] = field(default_factory=lambda: [0.5, 1.0])
    scale_length2: List[float] = field(default_factory=lambda: [0.1, 1.0])
    scale_factor1: float = 0.2
    scale_factor2: float = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    t_tr: float = 10.0

    epochs: int = 1e3
    n_batches : int = 10
    lr: float = 3e-4
    lr_end_factor : float = 1e-2 # learning ratefactor

    loss_weights: List[float] = field(default_factory=lambda: [5, 1e3, 10])

class data():   
    
    def __init__(self, cfg = Config()):

        self.N_pde = cfg.N_pde
        self.Ny_pde = cfg.Ny_pde
        self.N_ic = cfg.N_ic
        self.Ny_ic = cfg.Ny_ic
        self.N_bc = cfg.N_bc
        self.Ny_bc = cfg.Ny_bc
        self.b1 = cfg.b1_dim
        self.b2 = cfg.b2_dim
        # self.device = cfg.device 
        self.dtype = torch.float32
        self.SL1_min = cfg.scale_length1[0]
        self.SL1_max = cfg.scale_length1[1]
        self.SL2_min = cfg.scale_length2[0]
        self.SL2_max = cfg.scale_length2[1]
        self.SF1 = cfg.scale_factor1
        self.SF2 = cfg.scale_factor2
        self.sensors1 = np.linspace(0,1,self.b1) #Position of sensors
        self.sensors2 = np.linspace(0,1,self.b2) #Position of sensors
        self.num_batches = cfg.num_batches
        
        try:
            param = pybamm.ParameterValues(cfg.param_set)
        except Exception as e:
            raise RuntimeError(
                f"Could not load PyBaMM parameter values from '{cfg.param_set}'"
            ) from e
        
        self.param = param
        self.t_tr = cfg.t_tr

        self.C = param['Nominal cell capacity [A.h]']

        if cfg.electrode == 'Negative' or cfg.electrode == 'Positive':
            self.Electrode = cfg.electrode
        else: 
            raise ValueError('Electrode must be either "Negative" or "Positive".')
        
        tau = 0.1 # --> x>2*tau, g(x) = 1    
        x = np.linspace(0,1/tau, self.b1)
        self.g = 1 - np.exp(-x**2); ##we force to be f1 at t = 0, bu we also force the concentration to be zero and have a null derivative at the center of the domain
        # self.g = np.ones(self.b1,)


    def data_pde(self, N_pde=None, Ny_pde=None):
        
        if N_pde == None or Ny_pde == None :
            N_pde = self.N_pde
            Ny_pde = self.Ny_pde
                
        X_aux = np.zeros([1, Ny_pde, 2 + self.b1 + self.b2])
        
        soboleng_pde = torch.quasirandom.SobolEngine(dimension=2)
        coll_points_pde =  soboleng_pde.draw(Ny_pde).detach().numpy()

        coll_points_pde[coll_points_pde[:, 1] == 0, 1] = 0.01

        first_time = True


        
        for idx in range(N_pde):
            
            # f1 = F1[idx,:]
            # f2 = F2[idx,:]
            scl = np.random.uniform(self.SL1_min, self.SL1_max)
            f1 = generate_grf(self.b1, scale_length=scl)*self.SF1
            f1 -= f1[0] # Concentration in centre is always null --> observer is designed in this way
            f1 *= self.g

            scl = np.random.uniform(self.SL2_min, self.SL2_max)
            f2 = generate_grf(self.b2, scale_length=scl)*self.SF2 # Current is normalized --> is multiplied later
            
            if idx % 10 == 0:
                f2 = np.ones_like(f2)*np.random.normal(0,1)
            
            if idx % 10 == 1:
                f1 = np.zeros_like(f1)

            X_aux[0,:,:2]=coll_points_pde
            X_aux[0,:,2:2+self.b1]= f1
            X_aux[0,:,-self.b2:]= f2       
            
            if first_time:
                
                X_pde = X_aux.copy()
                first_time = False
            
            else:
                X_pde = np.concatenate((X_pde,X_aux),axis = 0)
    
        
        return torch.tensor(X_pde, dtype=self.dtype) #, device=self.device) 
 
    def data_ic(self, N_ic=None, Ny_ic=None):
        
        if N_ic == None or Ny_ic == None :
            N_ic = self.N_ic
            Ny_ic = self.Ny_ic
            
        X_aux = np.zeros([1, Ny_ic, 2 + self.b1 + self.b2 + 1])
        
        soboleng_ic = torch.quasirandom.SobolEngine(dimension=1)
        coll_points_ic =  soboleng_ic.draw(Ny_ic).detach().numpy()
        
        first_time = True
        
        for idx in range(N_ic):
            
            # f1 = F1[idx,:]
            # f2 = F2[idx,:]
            
            scl = np.random.uniform(self.SL1_min, self.SL1_max)
            f1 = generate_grf(self.b1, scale_length=scl)*self.SF1
            f1 -= f1[0] # Concentration in centre is always null --> observer is designed in this way
            f1 *= self.g
            scl = np.random.uniform(self.SL2_min, self.SL2_max)
            f2 = generate_grf(self.b2, scale_length=scl)*self.SF2 # Current is normalized --> is multiplied later
                        
            ## Every 10 profiles, impose also a constant one 
            if idx % 10 == 2:
                f2 = np.ones_like(f2)*np.random.normal(0,1)
            if idx % 10 == 3:
                f1 *= 0
            
            f1x = np.interp(coll_points_ic, self.sensors1, f1) # Function evaluated in the coordinate
            
            X_aux[0,:,1:2]=coll_points_ic
            X_aux[0,:,2:2+self.b1] = f1
            X_aux[0,:,2+self.b1:2+self.b1+self.b2] = f2
            X_aux[0,:,-1:] = f1x
            
            if first_time:
                X_ic = X_aux.copy()
                first_time = False
            else:
                X_ic = np.concatenate((X_ic,X_aux),axis = 0)
    
        return torch.tensor(X_ic, dtype=self.dtype) #, device=self.device) 
    
    def data_bc(self, N_bc=None, Ny_bc=None):
        
        if N_bc == None or Ny_bc == None :
            N_bc = self.N_bc
            Ny_bc = self.Ny_bc
        
        X_aux = np.zeros([1, Ny_bc, 2 + self.b1 + self.b2 + 1])
        
        soboleng_bc = torch.quasirandom.SobolEngine(dimension=1)
        coll_points_bc =  soboleng_bc.draw(Ny_bc).detach().numpy()

        first_time = True
        
        for idx in range(N_bc):
           
            scl = np.random.uniform(self.SL1_min, self.SL1_max)
            f1 = generate_grf(self.b1, scale_length=scl)*np.random.uniform(0, self.SF1)
            f1 -= f1[0] # Concentration in centre is always null --> observer is designed in this way
            f1 *= self.g
            scl = np.random.uniform(self.SL2_min, self.SL2_max)
            f2 = generate_grf(self.b2, scale_length=scl)*np.random.uniform(0, self.SF2) # Current is normalized --> is multiplied later

            import matplotlib.pyplot as plt
            plt.plot(self.sensors2, f2)
                                    
            ## Every 10 profiles, impose also a constant one 
            if idx % 10 == 2:
                f2 = np.ones_like(f2)*np.random.normal(0,1)
            if idx % 10 == 3:
                f1 *= 0

            f2x = np.interp(coll_points_bc, self.sensors2, f2) # Function evaluated in the coordinate
            
            X_aux[0,:,:1]=coll_points_bc
            X_aux[0,:,1] = 1
            X_aux[0,:,2:2+self.b1] = f1
            X_aux[0,:,2+self.b1:2+self.b1+self.b2] = f2
            X_aux[0,:,-1:] = f2x
            
            if first_time:
                
                X_bc = X_aux.copy()
                first_time = False
            
            else:
                X_bc = np.concatenate((X_bc,X_aux),axis = 0)
    
        return torch.tensor(X_bc, dtype=self.dtype) #, device=self.device) 
    
    def data_val(self):
        """
        Idea is to use reference data for a 'DD' validation
        """
        import pybamm
        
        T_sim = 10000; dT = 1
        res = self.b1
        T_tr = self.t_tr*1.2 # Time used for training the nn model

        batt_model = pybamm.lithium_ion.SPM()
        # param = batt_model.default_parameter_values
        self.param.set_initial_stoichiometries(0.5)
        
        
        time_w = 600

        T_end = 0
        while T_end < 0.8*T_sim:

            t_eval = np.linspace(0, T_sim , int(T_sim/dT)+1)
            current = np.ones([len(t_eval)])

            k = 0
            for t in t_eval:
                if t%time_w==0:
                    II = np.clip(np.random.normal(0, 0.7), -1.5, 1.5)  # limit to ±1.5 C-rate
                current[k]=II
                k += 1

            current*= self.C

            var_pts = {
            "x_n": 10,  # negative electrode
            "x_s": 10,  # separator
            "x_p": 10,  # positive electrode
            "r_n": res,  # negative particle
            "r_p": res,  # positive particle
            }

            # Defining the experiment
            drive_cycle = np.column_stack([t_eval, current])
            experiment = pybamm.Experiment([pybamm.step.current(drive_cycle)])

            sim = pybamm.Simulation(batt_model, parameter_values=self.param, var_pts=var_pts, experiment = experiment)
            try:
                solution = sim.solve()
            except pybamm.SolverError:
                print("Solver failed (NaNs), regenerating current profile...")
                continue

            ## Results
            time1 = solution["Time [s]"].entries
            T_end = time1[-1]
            print("Pybam solved up to: ", time1[-1])

        TT = time1[-1]
        t_eval = t_eval[t_eval < TT]
        time1 = t_eval
        y_true =  solution[f"X-averaged {self.Electrode.lower()} particle concentration"](t_eval)
        current = solution["Current [A]"](t_eval)

        print('Nan in y_true:', np.isnan(y_true).any())
        print('Nan in current:', np.isnan(current).any())
        print('Max current:', np.max(current))
        print('Min current:', np.min(current))
        print('Dt max:', np.max(np.diff(time1)))
        print('Dt min:', np.min(np.diff(time1)))
        # c0 = y_true[0,0]
        # y_true -= c0

        val_pts = res
        
        X_dd = np.zeros([1,res*len(time1),2+self.b1+self.b2+1])
        r = np.linspace(0,1,res)
        k = 0

        for j in range(len(time1)):
            
            Time = time1[j]%(T_tr)
            
            if Time == 0:
                
                c0 = y_true[0,j].copy()
                cs_0 = np.interp(self.sensors1,r,y_true[:,j] - c0)[None,:]
                k+= 1
                
            X_dd[0,val_pts*j:val_pts*(j+1),0] = Time/self.t_tr # Normalize the time
            X_dd[0,val_pts*j:val_pts*(j+1),1] = r[-val_pts:]
            X_dd[0,val_pts*j:val_pts*(j+1),2:2+self.b1] = cs_0
            X_dd[0,val_pts*j:val_pts*(j+1),2+self.b1:2+self.b1+self.b2] = current[j]/self.C # Normalize the current
            X_dd[0,val_pts*j:val_pts*(j+1),-1] = y_true[-val_pts:,j] - c0

        return torch.tensor(X_dd, dtype = self.dtype) #, device = self.device) 
    
    def data_val_pi(self):
        
        x_val_pde = self.data_pde(50,1000)
        x_val_ic = self.data_ic(200,100)
        x_val_bc = self.data_bc(200,100)
        
        return (x_val_pde, x_val_ic, x_val_bc)

    def prepare_data(self):
        X_pde = self.data_pde()
        X_ic = self.data_ic()
        X_bc = self.data_bc()
        X_val = self.data_val() # Validation data are prepared in a slgithly different manner

        print(X_val.shape)

        t_val_max = max(X_val[:1,:,0])
        print(max(t_val_max))
        # Create DataLoaders
        num_batches = self.num_batches
        loader_pde = create_loader(X_pde, self.num_batches)
        loader_ic = create_loader(X_ic, self.num_batches)
        loader_bc = create_loader(X_bc, self.num_batches)
        loader_val = np.array_split(X_val, self.num_batches, axis=1)

        return (loader_pde, loader_ic, loader_bc, loader_val)

def create_loader(tensor, num_batches, shuffle=True):
    dataset_size = len(tensor)
    batch_size = dataset_size // num_batches

    # To handle cases where the dataset isn't perfectly divisible
    if dataset_size % num_batches != 0:
        batch_size += 1

    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=batch_size,
        shuffle=shuffle
    )
    return loader

if __name__ == "__main__":

    Data = data()
    x_dpe = Data.data_pde()

    # X_dd = Data.data_val().cpu().numpy()

    # import matplotlib.pyplot as plt
    # idx = 540
    # plt.figure()
    # plt.plot(Data.sensors1, X_dd[0,idx,2:2+Data.b1], 'orange')
    # plt.plot(X_dd[0,idx:idx+100,1],X_dd[0,idx:idx+100,-1], 'o')
    # plt.show()

    # # loaders = Data.prepare_data()
    # print('Done')

    n = 101
    x = np.linspace(0,1,n)
    f_x = generate_grf(n, scale_length=1)

    import matplotlib.pyplot as plt 

    plt.plot(x, f_x)
    plt.show()
    