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
        # 1. Initialize Weights randomly
        w: np.ndarray = np.random.rand(2)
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
    # --- SCENARIO 1: Fast Expert ---
    print("--- Training on Fast Expert Data ---")
    features_fast, expert_idx_fast = load_data("irl_data_fast.npz")
    trainer_fast: IRLTrainer = IRLTrainer(features_fast)
    history_fast: np.ndarray = trainer_fast.train(expert_idx_fast)
    
    # --- SCENARIO 2: Slow Expert ---
    print("\n--- Training on Slow Expert Data ---")
    features_slow, expert_idx_slow = load_data("irl_data_slow.npz")
    trainer_slow: IRLTrainer = IRLTrainer(features_slow)
    history_slow: np.ndarray = trainer_slow.train(expert_idx_slow)
    
    # --- PLOTTING ---
    plt.figure(figsize=(12, 5))
    
    # Plot Fast Expert Training
    plt.subplot(1, 2, 1)
    plt.plot(history_fast[:, 0], label='W_Deviation (Time)')
    plt.plot(history_fast[:, 1], label='W_Comfort (Jerk)')
    plt.title("Learning Fast Style\n(Goal: High Deviation W, Low Comfort W)")
    plt.xlabel("Epochs")
    plt.ylabel("Weight Value")
    plt.legend()
    plt.grid(True)
    
    # Plot Slow Expert Training
    plt.subplot(1, 2, 2)
    plt.plot(history_slow[:, 0], label='W_Deviation (Time)')
    plt.plot(history_slow[:, 1], label='W_Comfort (Jerk)')
    plt.title("Learning Slow Style\n(Goal: Low Deviation W, High Comfort W)")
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
