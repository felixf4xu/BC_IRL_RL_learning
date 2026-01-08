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
    # Case A: We learned that the driver is AGGRESSIVE
    learned_w_aggressive: np.ndarray = np.array([0.95, 0.05]) # High weight on Deviation
    
    # Case B: We learned that the driver is CHILL
    learned_w_chill: np.ndarray = np.array([0.05, 0.95])      # High weight on Comfort
    
    # Case C: WE LEARNED THIS FROM THE RL DEMO (Self-Discovery)
    # We found that 0.60 is the minimum 'safe' weight to avoid crashes.
    learned_w_rl: np.ndarray = np.array([0.60, 0.40]) 
    
    # 3. The Decision Making with Dynamic Context
    def drive(w_base: np.ndarray, label: str, is_emergency: bool = False) -> int:
        """
        In a dynamic system, the weights change based on 'is_emergency'.
        """
        # If it's an emergency, we ignore the base 'style' and go 100% Aggressive
        if is_emergency:
            w_active = np.array([1.0, 0.0]) # Emergency: Accuracy only, ignore comfort
            label = f"{label} [EMERGENCY!]"
        else:
            w_active = w_base
            
        costs: np.ndarray = np.dot(features, w_active)
        best_idx: int = int(np.argmin(costs))
        print(f"[{label}] AI chose trajectory index: {best_idx} with weights {w_active}")
        return best_idx

    idx_aggressive: int = drive(learned_w_aggressive, "Aggressive AI")
    idx_chill: int = drive(learned_w_chill, "Chill AI")
    idx_rl: int = drive(learned_w_rl, "RL Discovered AI")
    idx_emergency: int = drive(learned_w_chill, "Chill AI", is_emergency=True)
    
    # 4. Visualization of the "Run"
    plt.figure(figsize=(12, 7))
    
    # Plot all candidates in light gray
    for i, traj in enumerate(candidates):
        plt.plot(x_axis, traj, color='gray', alpha=0.1)
    
    # Plot the choices
    plt.plot(x_axis, candidates[idx_aggressive], 'r-', linewidth=2, label='Aggressive Style')
    plt.plot(x_axis, candidates[idx_chill], 'b-', linewidth=2, label='Chill Style')
    plt.plot(x_axis, candidates[idx_rl], 'g-', linewidth=2, label='RL Discovered Style')
    plt.plot(x_axis, candidates[idx_emergency], 'k--', linewidth=3, label='Chill AI in EMERGENCY (Dynamic Shift)')
    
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
