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
        # x: Longitudinal distance (forward) in meters. 
        self.x: np.ndarray = np.linspace(0, 40, 50) 
        
        # Two Lane centers
        self.LANE_1_Y: float = 0.0
        self.LANE_2_Y: float = 3.5
        
        # Static Obstacle: Middle of Lane 1 at x=20m
        self.OBS_X: float = 20.0
        self.OBS_Y: float = 0.0
        
        candidates_list: List[np.ndarray] = []
        
        # 1. Staying in Lane 1 (10 variations of jitter)
        for noise in np.linspace(-0.5, 0.5, 10):
            candidates_list.append(np.full_like(self.x, self.LANE_1_Y + noise))
            
        # 2. Staying in Lane 2 (10 variations of jitter)
        for noise in np.linspace(-0.5, 0.5, 10):
            candidates_list.append(np.full_like(self.x, self.LANE_2_Y + noise))
            
        # 3. Lane Change 1 -> 2 (10 variations of smoothness)
        for T in np.linspace(10, 40, 10):
            y = np.zeros_like(self.x)
            for i, xi in enumerate(self.x):
                if xi < T:
                    p = xi / T
                    y[i] = self.LANE_1_Y + (self.LANE_2_Y - self.LANE_1_Y) * (3*p**2 - 2*p**3)
                else:
                    y[i] = self.LANE_2_Y
            candidates_list.append(y)
            
        # 4. Lane Change 2 -> 1 (10 variations of smoothness)
        for T in np.linspace(10, 40, 10):
            y = np.zeros_like(self.x)
            for i, xi in enumerate(self.x):
                if xi < T:
                    p = xi / T
                    y[i] = self.LANE_2_Y + (self.LANE_1_Y - self.LANE_2_Y) * (3*p**2 - 2*p**3)
                else:
                    y[i] = self.LANE_1_Y
            candidates_list.append(y)
            
        self.candidates: np.ndarray = np.array(candidates_list)
        
        # Features: We now calculate deviation to the NEAREST lane center
        def calc_lane_dev(traj: np.ndarray) -> float:
            dev1 = (traj - self.LANE_1_Y)**2
            dev2 = (traj - self.LANE_2_Y)**2
            return float(np.sum(np.minimum(dev1, dev2)))
            
        # Feature 3: Obstacle Cost (Proximity to the static obstacle)
        def calc_obs_cost(traj: np.ndarray) -> float:
            # Distance to obstacle at the specific x-coordinate where it exists
            idx = np.argmin(np.abs(self.x - self.OBS_X))
            dist_sq = (traj[idx] - self.OBS_Y)**2
            # Exponential penalty: very high if near, zero if far
            return float(np.exp(-dist_sq)) 
            
        self.feat_dev: np.ndarray = np.array([calc_lane_dev(traj) for traj in self.candidates])
        self.feat_com: np.ndarray = np.array([np.sum(np.diff(traj, n=2)**2) for traj in self.candidates])
        self.feat_obs: np.ndarray = np.array([calc_obs_cost(traj) for traj in self.candidates])
        
        # Normalize features for stability in IRL
        self.feat_dev /= (self.feat_dev.max() + 1e-6)
        self.feat_com /= (self.feat_com.max() + 1e-6)
        self.feat_obs /= (self.feat_obs.max() + 1e-6)
        
        # Combined Feature Matrix [Num_Candidates, 3]
        self.features: np.ndarray = np.stack([self.feat_dev, self.feat_com, self.feat_obs], axis=1)

    def get_features(self) -> np.ndarray:
        return self.features

class Expert:
    def __init__(self, w_deviation: float, w_comfort: float, w_obstacle: float) -> None:
        self.w: np.ndarray = np.array([w_deviation, w_comfort, w_obstacle])
        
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
    
    # --- 1. Safe Expert (Avoids Obstacles) ---
    # High weight on Obstacle (2.0), Moderate on Deviation (1.0), Low on Comfort (0.1)
    safe_expert: Expert = Expert(w_deviation=1.0, w_comfort=0.1, w_obstacle=5.0)
    safe_choice: int = safe_expert.choose_trajectory(features)
    
    print(f"Safe Expert chose trajectory index: {safe_choice} (Avoids Obstacle)")
    np.savez(os.path.join(script_dir, "irl_data_safe.npz"), 
             features=features, 
             expert_idx=safe_choice,
             true_weights=np.array([1.0, 0.1, 5.0]))
             
    # --- 2. Risky Expert (Cares less about Obstacles) ---
    # Low weight on Obstacle (0.5), High on Deviation (1.0)
    risky_expert: Expert = Expert(w_deviation=1.0, w_comfort=0.1, w_obstacle=0.5)
    risky_choice: int = risky_expert.choose_trajectory(features)
    
    print(f"Risky Expert chose trajectory index: {risky_choice} (Might get close to Obstacle)")
    np.savez(os.path.join(script_dir, "irl_data_risky.npz"), 
             features=features, 
             expert_idx=risky_choice,
             true_weights=np.array([1.0, 0.1, 0.5]))

    print("Data generation complete.")

if __name__ == "__main__":
    generate_data()
