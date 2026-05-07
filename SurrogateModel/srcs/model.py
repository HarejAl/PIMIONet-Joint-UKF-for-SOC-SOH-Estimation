import json
import torch 
import torch.nn as nn 
import torch.nn.init as init

import srcs

class MIONet(nn.Module): 
    def __init__(self, branch1_dim, branch2_dim, trunk_dim, hidden_dim, number_of_hidden_layers): 
        super(MIONet, self).__init__()
        
        activation_fn=nn.Tanh()

        layer_width = branch1_dim
        layers1 = []
        
        for n_layer in range(number_of_hidden_layers):
            layers1.append(nn.Linear(layer_width,hidden_dim))
            layers1.append(activation_fn)
            layer_width = hidden_dim
        
        self.branch1 = nn.Sequential(*layers1)
        
        layer_width = branch2_dim
        layers2 = []
        for n_layer in range(number_of_hidden_layers):
            layers2.append(nn.Linear(layer_width,hidden_dim))
            layers2.append(activation_fn)
            layer_width = hidden_dim
        
        self.branch2 = nn.Sequential(*layers2)
        
        layer_width = trunk_dim
        layers3 = []
        layers3.append(nn.Linear(layer_width,hidden_dim))
        layer_width = hidden_dim
        for n_layer in range(1,number_of_hidden_layers):
           layers3.append(nn.Linear(layer_width,hidden_dim))
           layers3.append(activation_fn)
       
        self.trunk = nn.Sequential(*layers3) 

        for layer in self.branch1:
            if isinstance(layer, nn.Linear):
                init.xavier_uniform_(layer.weight)
                init.zeros_(layer.bias)
                
        for layer in self.branch2:
            if isinstance(layer, nn.Linear):
                init.xavier_uniform_(layer.weight)
                init.zeros_(layer.bias)
        
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                init.xavier_uniform_(layer.weight)
                init.zeros_(layer.bias)
        
        
    def forward(self, x1,x2, cs_0, current): # Process each input stream 
        out1 = self.branch1(cs_0) 
        out2 = self.branch2(current) 
        x = torch.cat((x1,x2),2)
        out_trunk = self.trunk(x) 
        # dot_product = torch.mul(torch.mul(out1,out2),out_trunk)
        dot_product = out1*out2*out_trunk
        output = torch.sum(dot_product,2)
        return torch.unsqueeze(output,2)
    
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
    def __init__(self,NN_model, b1, n, t_tr = 20.0, C_ah = 5.0):
        """
        :param NN_model: Trained MIONet model
        :param b1: # sensor points in branch 1
        :param n: # of states (discretization points in the particle = dim of teh output of the model)
        :param t_tr: Time scaling factor --> TIME IS NORMALIZED BY THIS FACTOR IN THE TRAINED MODEL. If you retrain a model then remove it since in the latest version it has been removed
        :param C_ah: Nominal cell capacity [A.h] --> NORMALIZE CURRENT
        """

        self.network = NN_model
        self.sensor_pts = b1 ## Depends on the trained model (b1 in training.py) --> = 31 for saved models
        self.N = n
        self.t_tr = t_tr
        self.C_ah = C_ah
        self.t = torch.tensor(np.ones([self.N,1]),dtype=torch.float32)/t_tr # In the saved model the time was scaled by 10. If you retrain a model then remove it since in the latest version it has been removed
        self.ksi = torch.tensor(np.linspace(0,1,self.N)[:,None],dtype=torch.float32)
        
    def predict(self, Cs_0, dT, I):
        
        if self.N != self.sensor_pts:
            Cs_0 = np.interp(np.linspace(0,1,self.sensor_pts), np.linspace(0,1,self.N), Cs_0)
        
        cs_0 =torch.tensor(Cs_0,dtype=torch.float32)
        i = torch.tensor(np.array([[I]]),dtype=torch.float32)/self.C_ah
        
        t_ksi = torch.cat((self.t*dT,self.ksi),1)
        y = self.network.predict(t_ksi,cs_0, i)
        
        return y.detach().numpy()

def load_model(RUN_DIR, N_states = 10):
    ##################### MIONet prediction ##################### 
    CKPT_PATH = RUN_DIR / "checkpoints" / "best.pt"
    CONFIG_PATH = RUN_DIR / "config.json"

    DEVICE = "cpu"

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")

    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)

    mionet = ckpt["model"]
    mionet.to(DEVICE)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    b1 = cfg["config_dict"]["b1_dim"]
    b2 = cfg["config_dict"]["b2_dim"]
    T_tr = cfg["config_dict"]["t_tr"]

    model = Model(mionet, b1 = b1, n = N_states, t_tr=T_tr, C_ah = 5.0) # Initialize the PINN wrapper for MIONet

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
    RUN_DIR = Path(r"runs\Negative_039")  

    model = load_model(RUN_DIR, N_states=10)

