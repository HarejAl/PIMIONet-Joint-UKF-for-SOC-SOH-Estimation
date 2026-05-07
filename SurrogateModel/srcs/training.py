from dataclasses import dataclass
import torch 
import torch.nn as nn 
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.init as init
from torch.utils.data import DataLoader, TensorDataset
import math
from torch.optim.lr_scheduler import LinearLR
from typing import Dict, List, Optional, Tuple
import pybamm 

## Configurates the model and training process
@dataclass
class TrainerConfig:
    electrode: str = "Electrode"
    param_set: str = "Mohtat2020"
    b1_dim: int = 50
    b2_dim: int = 50
    t_tr: float = 100.0
    epochs: int = 1e3
    lr: float = 3e-4
    lr_end_factor : float = 1e-2 # learning ratefactor
    save_every_epochs: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_every: int = 25# log every n epochs

class Trainer():
    def __init__(self, model: nn.Module, cfg = TrainerConfig, tracker = None):
        """
        T_tr is the training time !!!
        """
        self.network = model.to(cfg.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=cfg.lr)
        self.device = cfg.device
        self.b1 = cfg.b1_dim # Update 
        self.b2 = cfg.b2_dim # Update 
        self.sensors1 = np.linspace(0,1,self.b1)
        self.T_tr = cfg.t_tr
        Electrode = cfg.electrode
        self.num_epochs = cfg.epochs
        self.scheduler = LinearLR(self.optimizer,
                        start_factor=1.0,  # start at 100% of 0.01
                        end_factor=cfg.lr_end_factor,    # end at 0 (zero learning rate)
                        total_iters=self.num_epochs    
                        )
        self.W_pde = cfg.loss_weights[0]
        self.W_ic = cfg.loss_weights[1]
        self.W_bc = cfg.loss_weights[2]
        self.tracker = tracker
        self.change_opt = True

        ## EM parameter values
        try:
            param = pybamm.ParameterValues(cfg.param_set)
        except Exception as e:
            raise RuntimeError(
                f"Could not load PyBaMM parameter values from '{cfg.param_set}'"
            ) from e
        
        self.param = param
        
        ## Some of the PI loss terms depend on some physical values 
        Diff = param[f'{Electrode} electrode diffusivity [m2.s-1]']
        self.Ds=Diff(0.5,298.15).value

        F = param['Faraday constant [C.mol-1]'] 
        epsilon = param[f'{Electrode.capitalize()} electrode active material volume fraction']
        self.Rs = param[f'{Electrode.capitalize()} particle radius [m]']
        L = param[f'{Electrode.capitalize()} electrode thickness [m]']
        cs_max = param[f'Maximum concentration in {Electrode.lower()} electrode [mol.m-3]']
        # Automatically assigns parameter values based on the selected electrode
        a = 3*epsilon/self.Rs
        W=param['Electrode width [m]'] # Electrode height [m]
        H=param['Electrode height [m]']
        self.C = param['Nominal cell capacity [A.h]']
        self.j0_aux = W*H*self.Ds*cs_max*F*a*L/self.Rs ## Appears in BC2

        if Electrode == 'Negative' or Electrode == 'Positive':
            self.sign = 1 if Electrode == 'Negative' else -1   ### dc/dksi(ksi = 1) = -i*sign*C/j0_aux
        else: 
            raise ValueError('Electrode must be either "Negative" or "Positive".')
        
    
    def loss_pde(self, X):
        
        t = X[:,:,:1].requires_grad_()
        ksi = X[:,:,1:2].requires_grad_()
        cs_0 = X[:,:1,2:2+self.b1]
        i = X[:,:1,2+self.b1:2+self.b1+self.b2]
        
        y = self.network(t, ksi, cs_0, i)
        y_t = torch.autograd.grad(y, t, grad_outputs=torch.ones_like(y),  create_graph=True)[0]
        y_ksi = torch.autograd.grad(y, ksi, grad_outputs=torch.ones_like(y),  create_graph=True)[0]
        y_ksi_ksi = torch.autograd.grad(y_ksi, ksi, grad_outputs=torch.ones_like(y_ksi),  create_graph=True)[0]

        loss = (2*y_ksi/ksi + y_ksi_ksi) - y_t*self.Rs**2/self.Ds/self.T_tr
        return torch.mean(loss**2)
    
    def loss_ic(self, XX):
        ksi = XX[:,:,1:2]
        t = torch.zeros_like(ksi)
        cs_0 = XX[:,:1,2:2+self.b1]
        y_true = XX[:,:,-1:]
        i = XX[:,:1,2+self.b1:2+self.b1+self.b2]
        
        y = self.network(t, ksi, cs_0, i)
        loss = y_true - y

        return torch.mean(loss**2)

    def loss_bc1(self, X):
   
        t = X[:,:,:1]
        ksi = torch.zeros_like(t).requires_grad_()
        cs_0 = X[:,:1,2:2+self.b1]
        i = X[:,:1,2+self.b1:2+self.b1+self.b2]
        
        y = self.network(t, ksi, cs_0, i)
        y_ksi = torch.autograd.grad(y, ksi, grad_outputs=torch.ones_like(y),  create_graph=True)[0]
        return torch.mean(y_ksi**2)
    
    def loss_bc2(self, X):
        t = X[:,:,:1]
        ksi = torch.ones_like(t).requires_grad_()
        cs_0 = X[:,:1,2:2+self.b1]
        i = X[:,:1,2+self.b1:2+self.b1+self.b2]
        
        y = self.network(t, ksi, cs_0, i)
        y_ksi = torch.autograd.grad(y, ksi, grad_outputs=torch.ones_like(y),  create_graph=True)[0]
        loss = y_ksi + self.sign*i*self.C/self.j0_aux
        return torch.mean(loss**2)
    
    def loss_dd(self, XX):
        t = XX[:,:,:1]
        ksi = XX[:,:,1:2]
        cs_0 = XX[:,:,2:2+self.b1]
        i = XX[:,:,2+self.b1:2+self.b1+self.b2]
        y_true = XX[:,:,-1:]

        y = self.network(t, ksi, cs_0, i)

        loss = y_true - y
        
        return torch.mean(loss**2)
        
    def replace_optimizer(self):
        self.optimizer = torch.optim.LBFGS(self.network.parameters(),
                                    lr = 1e-2,
                                    max_iter=100,
                                    tolerance_grad=1e-6,
                                    tolerance_change=1e-9,
                                    line_search_fn = "strong_wolfe")
        self.tracker.log_every = 2
        self.change_opt = False
        
    def train(self, loader_pde, loader_ic, loader_bc, loader_val, only_LBFGS = False):
        if only_LBFGS:
            self.replace_optimizer()
            print("Training with only LBFGS optimizer.")
        
        ## Prep the DSs
        def closure():
            self.optimizer.zero_grad()
            loss_pde = self.loss_pde(X_pde)*self.W_pde
            loss_ic = self.loss_ic(X_ic)*self.W_ic
            loss_bc1 = self.loss_bc1(X_bc)*self.W_bc
            loss_bc2 = self.loss_bc2(X_bc)*self.W_bc
            loss_dd = self.loss_dd(X_val)*1e5#
            loss = loss_pde + loss_ic + loss_bc1 + loss_bc2 + loss_dd
            loss.backward()
            
            pde_loss.append(loss_pde.item())
            ic_loss.append(loss_ic.item())
            bc_loss.append((loss_bc1.item()+loss_bc2.item()))
            dd_loss.append(loss_dd.item())
            
            return loss 
        
        self.network.train()
        from tqdm import tqdm
        for epoch in tqdm(range(self.num_epochs), desc = 'Training : '):
            
            epoch_loss = 0
            val_loss = 0
            
            pde_loss = []; bc_loss = []; ic_loss = []; dd_loss = []
            
            n = 0
            for batch_pde, batch_ic, batch_bc, X_val in zip(loader_pde, loader_ic, loader_bc, loader_val):

                X_pde = batch_pde[0].to(self.device)
                X_ic = batch_ic[0].to(self.device)
                X_bc = batch_bc[0].to(self.device)
                X_val = X_val.to(self.device)
                loss = self.optimizer.step(closure)                
                epoch_loss += loss.item()
                with torch.no_grad():  # Disable gradient tracking
                    val_loss += self.loss_dd(X_val).item()
                n += 1

            epoch_loss /= max(1,n)
            val_loss /= max(1,n)
            pde_loss = np.mean(pde_loss)
            ic_loss = np.mean(ic_loss)
            bc_loss = np.mean(bc_loss)
            dd_loss = np.mean(dd_loss)

            if epoch > 0.8*self.num_epochs and self.change_opt: # You can add that at frist early stopping the optimizer is swithched
                self.replace_optimizer()
                print(f"Optimizer change at iteration {epoch}.")
                
            if math.isnan(loss.item()):
                print(f"NaN detected at iteration {epoch}, stopping loop.") # Sometimes Nan appears when using LBFGS with a too high lr
                break
            
            if self.tracker is not None:
                self.tracker.update(epoch, self.network, self.optimizer, train_loss=epoch_loss, val_loss=val_loss, pde_loss = pde_loss, ic_loss = ic_loss, bc_loss = bc_loss, dd_loss = dd_loss)
                if self.tracker.early_stop_check(epoch=epoch): 
                    if self.change_opt:
                        self.replace_optimizer()
                        print(f"Optimizer change at iteration {epoch}.")
                        self.tracker.best_epoch = epoch
                        self.tracker.patience = 20
                    else: 
                        break
            else:
                print(f"Epoch {epoch} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}")

            if epoch % 50 == 0:
                print(f'epoch: {epoch}, lr: {self.optimizer.param_groups[0]["lr"]:.2e}')
            
            if self.scheduler is not None and self.change_opt:
                self.scheduler.step()
               
        if self.tracker is not None:
            self.tracker.close()
        # return lossTracker
         
    def evaluation(self, X_eval):
        
        loss_eval = self.loss_dd(X_eval).item()
        
        print('Evaluation loss on an unseen set of data: {:10.2e} (MSE)'.format(loss_eval))
        
        return loss_eval
        
    def predict(self, res, dT, Cs_0, Curr):
        
        T = np.ones([1,res,1])*dT
        Ksi = np.zeros((1,res,1))
        Ksi[0,:,0] = np.linspace(0,1,res)
        
        t = torch.tensor(T,dtype=torch.float32)
        ksi = torch.tensor(Ksi,dtype=torch.float32)
        cs_0 =torch.tensor(Cs_0,dtype=torch.float32)
        curr =torch.tensor(np.array([[Curr]]),dtype=torch.float32)

        y = self.network(t, ksi, cs_0, curr)
        return y.detach().numpy()[0,:,:1]
    