import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from srcs.prepData import Config, data
from srcs.model import MIONet
from srcs.trainingTracker import TrainingTracker
from srcs.training import Trainer
import torch

config_params = {
    "electrode": "Negative",
    "param_set": "Mohtat2020",
    "b1_dim": 31,
    "b2_dim": 1,
    "hidden_dim": 50,
    "num_hidden_layers": 6,

    "Ny_pde": 10_000,
    "Ny_bc": 1000,
    "Ny_ic": 100,

    "N_pde": 500,
    "N_bc": 1000,
    "N_ic": 1000,

    "num_batches": 25,

    "scale_length1": [0.5, 1.0],
    "scale_length2": [0.1, 1.0],
    "scale_factor1": 0.2,
    "scale_factor2": 2,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "t_tr": 25.0,

    "epochs": 1000,          # avoid 1e3 -> float
    "lr": 5e-4,
    "lr_end_factor": 1e-2,  # The lr will decrease 100times up to the end of training

    "loss_weights": [1e-2, 1e3, 100]
}

cfg = Config(**config_params)
Data = data(cfg)

model = MIONet(branch1_dim = config_params['b1_dim'], branch2_dim = config_params['b2_dim'], 
               trunk_dim = 2, hidden_dim = config_params['hidden_dim'],
                 number_of_hidden_layers = config_params["num_hidden_layers"])

tracker = TrainingTracker(
    run_base_dir='SurrogateModel\\runs\\LG50_cell',
    run_name=config_params['electrode'],
    monitor="val_loss",
    mode="min",
    config={'config_dict' : config_params},
    log_every=10,
    save_full_model_object=True,
    patience=50,    
    plot_keys=['loss', 'val_loss', 'pde_loss','ic_loss','bc_loss'], 
)

loader_pde, loader_ic, loader_bc, loader_val = Data.prepare_data()
trainer = Trainer(model, cfg, tracker = tracker)
trainer.train(loader_pde, loader_ic, loader_bc, loader_val)