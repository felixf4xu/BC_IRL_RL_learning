import numpy as np
import os
from typing import List, Tuple

class TrajectoryEnvironment:
    """
    CONCEPT: THE ENVIRONMENT
    This class represents the "Search Space" or "World" the car lives in.
    It contains all possible paths (Candidates) and the mathematical 
    description of those paths (Features).
    """
    def __init__(self) -> None:
        # Setup the environment and candidates
        # x: Longitudinal distance (forward) in meters. 
        # Here we look 40 meters ahead.
        self.x: np.ndarray = np.linspace(0, 40, 50) 
        
        # target_y: Target lateral position (side-to-side) in meters.
        # e.g., 5.0m could represent the center of the adjacent lane.
        self.target_y: float = 5.0
        
        # The Candidates: All possible options the car could choose from.
        # In IRL, the expert selects one of these options.
        candidates_list: List[np.ndarray] = []
        
        # T: Lane Change Completion Distance (meters)
        # Small T (e.g., 10m) = Aggressive/Fast lane change.
        # Large T (e.g., 40m) = Gentle/Slow lane change.
        # This creates 20 different "driving strategies" for the AI to evaluate
        # - Some strategies are very "fast" (small T ), which minimize the time spent out of the target lane but cause high "jerk" (discomfort).
        # - Some strategies are very "slow" (large T ), which are very smooth but keep the car "between lanes" for a longer distance.
        for T in np.linspace(10, 40, 20): 
            y: np.ndarray = np.zeros_like(self.x)
            for i, xi in enumerate(self.x):
                if xi < T:
                    progress: float = xi / T
                    y[i] = self.target_y * (3*progress**2 - 2*progress**3)
                else:
                    y[i] = self.target_y
            candidates_list.append(y)
        self.candidates: np.ndarray = np.array(candidates_list)
        
        # The Features: How the AI "sees" the environment.
        # Instead of raw coordinates, we calculate costs like deviation and comfort.
        
        # Feature 1: Deviation (Sum of squared error from target)
        self.feat_dev: np.ndarray = np.array([np.sum((traj - self.target_y)**2) for traj in self.candidates])
        
        # Feature 2: Comfort (Sum of squared Jerk)
        self.feat_com: np.ndarray = np.array([np.sum(np.diff(traj, n=2)**2) for traj in self.candidates])
        
        # Normalize features for stability in IRL
        self.feat_dev /= self.feat_dev.max()
        self.feat_com /= self.feat_com.max()
        
        # Combined Feature Matrix [Num_Candidates, 2]
        self.features: np.ndarray = np.stack([self.feat_dev, self.feat_com], axis=1)

    def get_features(self) -> np.ndarray:
        return self.features

class Expert:
    def __init__(self, w_deviation: float, w_comfort: float) -> None:
        self.w: np.ndarray = np.array([w_deviation, w_comfort])
        
    def choose_trajectory(self, feature_matrix: np.ndarray) -> int:
        """
        CONCEPT: THE CHOICE
        The expert evaluates the environment (feature_matrix) using their 
        internal weights (self.w) and makes a decision.
        """
        costs: np.ndarray = np.dot(feature_matrix, self.w)
        best_idx: int = int(np.argmin(costs)) # This index is "The Choice"
        return best_idx

def generate_data() -> None:
    env: TrajectoryEnvironment = TrajectoryEnvironment()
    features: np.ndarray = env.get_features()
    
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    
    # --- 1. Fast Expert (Aggressive) ---
    # Wants to minimize Deviation (Weight=1.0). Doesn't care about Comfort (Weight=0.0).
    fast_expert: Expert = Expert(w_deviation=1.0, w_comfort=0.0)
    fast_choice: int = fast_expert.choose_trajectory(features)
    
    print(f"Fast Expert chose trajectory index: {fast_choice} (Low Deviation, High Jerk)")
    np.savez(os.path.join(script_dir, "irl_data_fast.npz"), 
             features=features, 
             expert_idx=fast_choice,
             true_weights=np.array([1.0, 0.0]))
             
    # --- 2. Slow Expert (Chill) ---
    # Doesn't care about Deviation (Weight=0.0). Wants to minimize Jerk (Weight=1.0).
    slow_expert: Expert = Expert(w_deviation=0.0, w_comfort=1.0)
    slow_choice: int = slow_expert.choose_trajectory(features)
    
    print(f"Slow Expert chose trajectory index: {slow_choice} (High Deviation, Low Jerk)")
    np.savez(os.path.join(script_dir, "irl_data_slow.npz"), 
             features=features, 
             expert_idx=slow_choice,
             true_weights=np.array([0.0, 1.0]))

    print("Data generation complete.")

if __name__ == "__main__":
    generate_data()
