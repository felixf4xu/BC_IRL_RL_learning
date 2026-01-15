import torch
import numpy as np
import matplotlib.pyplot as plt
from mlp_model import TrajectoryPlanner
import os

def visualize() -> None:
    # Get the directory where this script is located
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Load Model
    model: TrajectoryPlanner = TrajectoryPlanner()
    model.load_state_dict(torch.load(os.path.join(script_dir, "trajectory_model.pth")))
    model.eval() # Set to evaluation mode
    
    # 2. Load Data (use the last part as validation)
    states: np.ndarray = np.load(os.path.join(script_dir, "expert_states.npy"))
    trajs: np.ndarray = np.load(os.path.join(script_dir, "expert_trajs.npy"))
    
    # Let's pick 5 random indices from the validation set
    num_samples: int = len(states)
    val_start: int = int(0.8 * num_samples)
    indices: np.ndarray = np.random.choice(range(val_start, num_samples), 5)
    
    plt.figure(figsize=(12, 8))
    
    for i, idx in enumerate(indices):
        state: np.ndarray = states[idx]
        gt_traj: np.ndarray = trajs[idx]
        
        # Prepare input for model
        input_tensor: torch.Tensor = torch.from_numpy(state).float().unsqueeze(0) # Add batch dimension
        
        # Predict
        with torch.no_grad():
            pred_traj: np.ndarray = model(input_tensor).numpy().flatten()
            
        # Reshape to (N, 2) for plotting
        gt_points: np.ndarray = gt_traj.reshape(-1, 2)
        pred_points: np.ndarray = pred_traj.reshape(-1, 2)
        
        # Plot
        plt.subplot(2, 3, i+1)
        plt.plot(gt_points[:, 0], gt_points[:, 1], 'g.-', label='Ground Truth')
        plt.plot(pred_points[:, 0], pred_points[:, 1], 'r.--', label='Prediction')
        plt.plot(0, 0, 'bo', label='Car Start') # Car is always at (0,0) in local frame
        
        plt.title(f"Sample {idx}\nLat Err: {state[0]:.2f}, Head Err: {state[1]:.2f}")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.grid(True)
        if i == 0:
            plt.legend()
            
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'prediction_results.png'))
    print(f"Prediction results saved to {os.path.join(script_dir, 'prediction_results.png')}")

if __name__ == "__main__":
    visualize()
