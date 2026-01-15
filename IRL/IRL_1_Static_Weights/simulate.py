import numpy as np
import matplotlib.pyplot as plt
import os
from data_generator import TrajectoryEnvironment

def run_simulation() -> None:
    """
    CONCEPT: THE SIMULATION (APPLICATION)
    In a real simulation or on a real car, the TrajectoryEnvironment 
    would provide candidate paths for the CURRENT situation.
    The AI uses its LEARNED weights to pick the best path.
    """
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Setup the Environment
    # In a real run, this would happen every few milliseconds
    env: TrajectoryEnvironment = TrajectoryEnvironment()
    features: np.ndarray = env.get_features()
    candidates: np.ndarray = env.candidates
    x_axis: np.ndarray = env.x
    
    # 2. Mocking "Learned Weights" from training
    # In a real system, you would load these from a file after irl_train.py finishes.
    # Case A: We learned that the driver is SAFE
    learned_w_safe: np.ndarray = np.array([1.0, 0.1, 5.0]) # High weight on Obstacle
    
    # Case B: We learned that the driver is RISKY
    learned_w_risky: np.ndarray = np.array([1.0, 0.1, 0.5]) # Low weight on Obstacle
    
    # 3. The Decision Making
    def get_decision(w, label):
        costs = np.dot(features, w)
        best_idx = np.argmin(costs)
        return best_idx, candidates[best_idx]

    idx_safe, traj_safe = get_decision(learned_w_safe, "Safe")
    idx_risky, traj_risky = get_decision(learned_w_risky, "Risky")
    
    # 4. Visualization of the "Run"
    plt.figure(figsize=(10, 6))
    
    # Plot all candidates in light gray
    for i, traj in enumerate(candidates):
        plt.plot(x_axis, traj, color='gray', alpha=0.1)
    
    # Plot the choices
    plt.plot(x_axis, traj_safe, 'g-', linewidth=3, label='Safe Style Choice')
    plt.plot(x_axis, traj_risky, 'r-', linewidth=3, label='Risky Style Choice')
    
    plt.axhline(y=env.target_y, color='black', linestyle='--', label='Target Lane Center')
    plt.title("Simulation: AI Driving with Learned IRL Weights")
    plt.xlabel("Forward Distance (meters)")
    plt.ylabel("Lateral Position (meters)")
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(script_dir, 'simulation_run.png'))
    print(f"Simulation result saved to {os.path.join(script_dir, 'simulation_run.png')}")

if __name__ == "__main__":
    run_simulation()
