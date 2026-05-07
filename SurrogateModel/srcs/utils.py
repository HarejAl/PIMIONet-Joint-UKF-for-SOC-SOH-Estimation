from scipy.ndimage import gaussian_filter
import numpy as np 

def generate_grf(n, scale_length=0.2, L = 1):
    dL = L / max((n-1),1)
    SL = scale_length/dL # normalised scale length
    noise = np.random.normal(0, 1, (n,))
    grf = gaussian_filter(noise, sigma=SL)

    # Normalize the GRF
    if n > 1:
        grf -= np.mean(grf)
        grf /= np.std(grf)*2

    # grf -= grf[0]

    return grf 

from pathlib import Path
import torch
import sys

def export_state_dict(run_dir, ckpt_name="best.pt"):
    run_dir = Path(run_dir)
    
    ckpt_path = run_dir / "checkpoints" / ckpt_name

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ensure srcs is importable (needed if full model was saved)
    project_root = run_dir
    while project_root != project_root.parent and not (project_root / "srcs").exists():
        project_root = project_root.parent
    sys.path.insert(0, str(project_root))

    # load legacy checkpoint
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # extract state_dict
    if isinstance(ckpt, torch.nn.Module):
        state_dict = ckpt.state_dict()
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt  # assume raw state_dict

    # create model_state_dict folder
    sd_dir = run_dir / "model_state_dict"
    sd_dir.mkdir(exist_ok=True)

    # save portable checkpoint
    out_path = sd_dir / ckpt_name #.replace(".pt", "_sd.pt")
    torch.save({"model_state_dict": state_dict}, out_path)

    print(f"[OK] Saved state_dict to: {out_path}")


if __name__ == "__main__":

    import numpy as np
    import matplotlib.pyplot as plt

    # User settings
    Branch_dim = 1
    T = 1.0
    SL_min, SL_max = 0.1, 1
    SF = 2
    n_examples = 500

    # Bins: (low, high]
    bins = [
        (0.1, 0.3),
        (0.3, 0.6),
        (0.6, 1),
    ]

    # Sensor grid (where GRF is generated)
    sensor_points = np.linspace(0.0, T, Branch_dim)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(9, 9), sharex=True)

    for i in range(n_examples):
        sl = np.random.uniform(SL_min, SL_max)
        u_0 = generate_grf(Branch_dim, L=T, scale_length=sl)*np.random.uniform(0,SF)
        u_0 = np.asarray(u_0).reshape(-1)

        # assign to subplot
        ax = None
        for k, (a, b) in enumerate(bins):
            # Put sl in (a, b] except first bin includes left boundary
            if (k == 0 and (sl >= a) and (sl <= b)) or (k > 0 and (sl > a) and (sl <= b)):
                ax = axes[k]
                break

        # if sl falls outside (shouldn't), skip
        if ax is None:
            continue

        ax.plot(sensor_points, u_0, 'o') #, label=f"SL={sl:.2f}")

    # Format subplots
    titles = [
        "SL < 0.3",
        "Intermediate",
        "SL > 0.6",
    ]

    for ax, title in zip(axes, titles):
        ax.set_ylabel("u(t)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        # ax.legend(ncol=2, fontsize=8)

    axes[-1].set_xlabel("t")
    fig.tight_layout()
    plt.show()
