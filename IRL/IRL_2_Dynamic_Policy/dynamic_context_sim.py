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
    # Case A: We learned that the driver is SAFE
    learned_w_safe: np.ndarray = np.array([1.0, 0.1, 5.0]) # High weight on Obstacle
    
    # Case B: We learned that the driver is RISKY
    learned_w_risky: np.ndarray = np.array([1.0, 0.1, 0.5]) # Low weight on Obstacle
    
    # 3. The Decision Making with Dynamic Context
    def drive(w_base: np.ndarray, label: str, is_emergency: bool = False) -> int:
        """
        In a dynamic system, the weights change based on 'is_emergency'.
        """
        # If it's an emergency, we ignore the base 'style' and go 100% Safety
        if is_emergency:
            w_active = np.array([1.0, 0.1, 10.0]) # Emergency: Safety is priority #1
            label = f"{label} [EMERGENCY!]"
        else:
            w_active = w_base
            
        costs: np.ndarray = np.dot(features, w_active)
        best_idx: int = int(np.argmin(costs))
        print(f"[{label}] AI chose trajectory index: {best_idx} with weights {w_active}")
        return best_idx

    idx_safe: int = drive(learned_w_safe, "Safe AI")
    idx_risky: int = drive(learned_w_risky, "Risky AI")
    idx_emergency: int = drive(learned_w_risky, "Risky AI", is_emergency=True)
    
    # 4. Visualization of the "Run"
    plt.figure(figsize=(12, 7))
    
    # Plot all candidates in light gray
    for i, traj in enumerate(candidates):
        plt.plot(x_axis, traj, color='gray', alpha=0.1)
    
    # Plot the obstacle
    plt.plot(env.OBS_X, env.OBS_Y, 'ro', markersize=15, label='STATIC OBSTACLE')
    
    # Plot the choices
    plt.plot(x_axis, candidates[idx_safe], 'g-', linewidth=2, label='Safe Style')
    plt.plot(x_axis, candidates[idx_risky], 'r-', linewidth=2, label='Risky Style')
    plt.plot(x_axis, candidates[idx_emergency], 'k--', linewidth=3, label='Risky AI in EMERGENCY (Dynamic Shift)')
    
    # Draw Lane Boundaries and Centers
    plt.axhline(y=env.LANE_1_Y, color='gray', linestyle='--', alpha=0.5, label='Lane 1 Center')
    plt.axhline(y=env.LANE_2_Y, color='gray', linestyle='--', alpha=0.5, label='Lane 2 Center')
    
    # Boundary lines
    plt.axhline(y=env.LANE_1_Y - 1.75, color='black', linewidth=1)
    plt.axhline(y=(env.LANE_1_Y + env.LANE_2_Y)/2, color='black', linestyle=':', linewidth=1) # Dash line between lanes
    plt.axhline(y=env.LANE_2_Y + 1.75, color='black', linewidth=1)
    
    plt.title("Simulation: AI Driving with 2 Lanes")
    plt.xlabel("Forward Distance (meters)")
    plt.ylabel("Lateral Position (meters)")
    plt.ylim(-3, 7)
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(script_dir, 'simulation_run.png'))
    print(f"Simulation result saved to {os.path.join(script_dir, 'simulation_run.png')}")

if __name__ == "__main__":
    run_simulation()
