import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List, Tuple, Any

class IRLTrainer:
    def __init__(self, features: np.ndarray) -> None:
        self.features: np.ndarray = features

    def get_optimal_trajectory_idx(self, w: np.ndarray) -> int:
        """
        Finds the trajectory with lowest cost given weights w.
        Cost = w[0]*feat_dev + w[1]*feat_com
        """
        costs: np.ndarray = np.dot(self.features, w)
        return int(np.argmin(costs))

    def train(self, expert_traj_idx: int) -> np.ndarray:
        """
        The training process takes 'expert_traj_idx' (THE CHOICE) 
        and uses 'self.features' (THE ENVIRONMENT) to learn the weights.
        """
        # 1. Initialize Weights randomly (3 features: Dev, Comfort, Obstacle)
        w: np.ndarray = np.random.rand(3)
        # Keep weights positive
        w = np.abs(w) 
        
        learning_rate: float = 0.1
        history_w: List[np.ndarray] = [w.copy()]
        
        print(f"Expert chose trajectory #{expert_traj_idx}")
        expert_features: np.ndarray = self.features[expert_traj_idx]
        
        # 2. Training Loop (Structured Perceptron)
        for epoch in range(50):
            # A. Learner guesses best trajectory based on CURRENT weights
            learner_idx: int = self.get_optimal_trajectory_idx(w)
            learner_features: np.ndarray = self.features[learner_idx]
            
            # If the Learner's choice matches the Expert's Choice, we are happy!
            if learner_idx == expert_traj_idx:
                print(f"Epoch {epoch}: Learner matches Expert! (Traj #{learner_idx})")
                break
                
            # B. If they don't match, update weights to make the Expert's 
            # choice more "attractive" (lower cost) in the next iteration.
            
            # STUDY NOTE: Manual Update vs. loss.backward()
            # -------------------------------------------
            # In Behavior Cloning and Level 1 IRL (Structured Perceptron), we often 
            # think about the "gradient" or the "difference" manually.
            # 'diff' is effectively the gradient of the loss.
            # We update 'w' directly using: w = w - learning_rate * gradient.
            #
            # In Level 3 (Neural Networks), you don't do this manually. You call:
            # 2. loss.backward() -> Automatically calculates all gradients via Chain Rule.
            # 3. optimizer.step() -> Automatically updates thousands of weights.
            
            # DIFFERENCE FROM BEHAVIOR CLONING:
            # IRL does NOT compare the trajectory shapes. It compares the FEATURES.
            # We find the difference between "What the Expert liked" vs "What I (Learner) liked".
            # We then update weights 'w' to close this "Feature Gap". It's "Learning the Why".
            diff: np.ndarray = expert_features - learner_features
            w = w - learning_rate * diff
            
            # Project weights to be non-negative
            w = np.maximum(w, 0.0)
            
            history_w.append(w.copy())
            print(f"Epoch {epoch}: Learner picked #{learner_idx}. Updated weights -> {w}")
            
        return np.array(history_w)

def load_data(filename: str) -> Tuple[np.ndarray, int]:
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    data: Any = np.load(os.path.join(script_dir, filename))
    return data['features'], int(data['expert_idx'])

def run_training() -> None:
    # --- SCENARIO 1: Safe Expert ---
    print("--- Training on Safe Expert Data ---")
    features_safe, expert_idx_safe = load_data("irl_data_safe.npz")
    trainer_safe: IRLTrainer = IRLTrainer(features_safe)
    history_safe: np.ndarray = trainer_safe.train(expert_idx_safe)
    
    # --- SCENARIO 2: Risky Expert ---
    print("\n--- Training on Risky Expert Data ---")
    features_risky, expert_idx_risky = load_data("irl_data_risky.npz")
    trainer_risky: IRLTrainer = IRLTrainer(features_risky)
    history_risky: np.ndarray = trainer_risky.train(expert_idx_risky)
    
    # --- PLOTTING ---
    plt.figure(figsize=(12, 5))
    
    # Plot Safe Expert Training
    plt.subplot(1, 2, 1)
    plt.plot(history_safe[:, 0], label='W_Deviation')
    plt.plot(history_safe[:, 1], label='W_Comfort')
    plt.plot(history_safe[:, 2], label='W_Obstacle')
    plt.title("Learning Safe Style\n(Goal: High Obstacle W)")
    plt.xlabel("Epochs")
    plt.ylabel("Weight Value")
    plt.legend()
    plt.grid(True)
    
    # Plot Risky Expert Training
    plt.subplot(1, 2, 2)
    plt.plot(history_risky[:, 0], label='W_Deviation')
    plt.plot(history_risky[:, 1], label='W_Comfort')
    plt.plot(history_risky[:, 2], label='W_Obstacle')
    plt.title("Learning Risky Style\n(Goal: Low Obstacle W)")
    plt.xlabel("Epochs")
    plt.ylabel("Weight Value")
    plt.legend()
    plt.grid(True)
    
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'irl_training_curve.png'))
    print(f"\nSaved training curves to {os.path.join(script_dir, 'irl_training_curve.png')}")

if __name__ == "__main__":
    run_training()
