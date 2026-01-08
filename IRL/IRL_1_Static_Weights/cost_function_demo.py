import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import os

class TrajectorySelector:
    def __init__(self) -> None:
        # Generate a fan of candidate trajectories
        # Simple polynomial paths: y = ax^2
        self.x: np.ndarray = np.linspace(0, 20, 50)
        self.candidates_list: List[np.ndarray] = []
        
        # Create 10 paths ranging from hard left turn to hard right turn
        for a in np.linspace(-0.1, 0.1, 10):
            y = a * self.x**2
            self.candidates_list.append(y)
            
        self.candidates: np.ndarray = np.array(self.candidates_list)

    def calculate_cost(self, trajectory: np.ndarray, w_deviation: float, w_comfort: float) -> float:
        """
        Calculate cost for a single trajectory based on weights.
        """
        # Feature 1: Lane Deviation (Distance from y=0 at the end)
        # We want to stay in the center (y=0)
        final_y: float = trajectory[-1]
        deviation_cost: float = float(final_y**2)
        
        # Feature 2: Comfort (Smoothness/Jerk)
        # Approximated by the second derivative (curvature)
        diffs: np.ndarray = np.diff(trajectory, n=2)
        comfort_cost: float = float(np.sum(diffs**2))
        
        # Total Cost
        total_cost: float = w_deviation * deviation_cost + w_comfort * comfort_cost
        return total_cost

    def select_best_trajectory(self, w_deviation: float, w_comfort: float) -> Tuple[int, List[float]]:
        best_idx: int = -1
        min_cost: float = float('inf')
        
        costs: List[float] = []
        
        for i, traj in enumerate(self.candidates):
            cost: float = self.calculate_cost(traj, w_deviation, w_comfort)
            costs.append(cost)
            
            if cost < min_cost:
                min_cost = cost
                best_idx = i
                
        return best_idx, costs

def visualize_costs() -> None:
    # Get the directory where this script is located
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    
    # Re-generating candidates for a Lane Change scenario
    x: np.ndarray = np.linspace(0, 40, 50)
    candidates: List[np.ndarray] = []
    target_y: float = 5.0
    
    # Generate paths with different "aggressiveness"
    durations: np.ndarray = np.linspace(10, 40, 5)
    for T in durations:
        y: np.ndarray = np.zeros_like(x)
        for i, xi in enumerate(x):
            if xi < T:
                progress: float = xi / T
                y[i] = target_y * (3*progress**2 - 2*progress**3)
            else:
                y[i] = target_y
        candidates.append(y)
    
    # Calculate costs for two different driver styles
    # Style A: Aggressive (Fast Lane Change)
    w_dev_A, w_com_A = 1.0, 0.01
    # Style B: Comfortable (Slow Lane Change)
    w_dev_B, w_com_B = 0.01, 1.0
    
    plt.figure(figsize=(10, 6))
    colors: List[str] = ['red', 'orange', 'green', 'blue', 'purple']
    
    for i, traj in enumerate(candidates):
        cost_A: float = np.sum((traj - target_y)**2) * w_dev_A + np.sum(np.diff(traj, n=2)**2) * w_com_A
        cost_B: float = np.sum((traj - target_y)**2) * w_dev_B + np.sum(np.diff(traj, n=2)**2) * w_com_B
        
        label: str = f"Path {i} (T={durations[i]:.0f}s)"
        plt.plot(x, traj, label=label, color=colors[i])
        print(f"{label} -> Aggressive Cost: {cost_A:.2f}, Comfortable Cost: {cost_B:.2f}")

    plt.axhline(y=target_y, color='black', linestyle='--', label='Target Lane')
    plt.title("Lane Change Candidates (Varying Aggressiveness)")
    plt.xlabel("Distance (m)")
    plt.ylabel("Lateral Position (m)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(script_dir, 'cost_demo.png'))
    print(f"Visualization saved to {os.path.join(script_dir, 'cost_demo.png')}")

if __name__ == "__main__":
    visualize_costs()
