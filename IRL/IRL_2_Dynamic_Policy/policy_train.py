import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple

# 1. The Policy Network (same as before)
class WeightPolicyNetwork(nn.Module):
    def __init__(self, input_size: int = 3, output_size: int = 3) -> None:
        super(WeightPolicyNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, output_size),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# 2. The Training Logic
def train_policy() -> None:
    # --- Setup ---
    model: WeightPolicyNetwork = WeightPolicyNetwork()
    optimizer: optim.Optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Synthetic Data: [Traffic, Rain, Obstacle_Ahead] -> Target Expert Choice
    training_data: List[Tuple[torch.Tensor, int]] = [
        (torch.tensor([0.1, 0.0, 0.0], dtype=torch.float32), 1), # Sunny: Choice 1 (Comfort)
        (torch.tensor([0.2, 0.0, 1.0], dtype=torch.float32), 0), # Obstacle: Choice 0 (Safety)
    ]
    
    # Features for three simple trajectories: [Deviation_Cost, Comfort_Cost, Obstacle_Cost]
    # Traj 0: Safe but Jerky [0.1, 0.9, 0.0]
    # Traj 1: Smooth but drifting [0.8, 0.2, 0.0]
    # Traj 2: Risky (Hits obstacle) [0.1, 0.1, 1.0]
    features: torch.Tensor = torch.tensor([
        [0.1, 0.9, 0.0], # Trajectory 0 (Safe)
        [0.8, 0.2, 0.0], # Trajectory 1 (Comfortable)
        [0.1, 0.1, 1.0]  # Trajectory 2 (Dangerous)
    ], dtype=torch.float32)

    print("--- Starting Policy Network Training ---")
    
    for epoch in range(100):
        total_loss: float = 0.0
        for state, expert_idx in training_data:
            optimizer.zero_grad()
            
            # 1. Forward Pass: Network predicts weights for this state
            predicted_w: torch.Tensor = model(state) # e.g., [0.5, 0.5]
            
            # 2. Calculate Costs: Cost = Weight * Features
            # costs = predicted_w[0]*features[:,0] + predicted_w[1]*features[:,1]
            traj_costs: torch.Tensor = torch.matmul(features, predicted_w)
            
            # 3. Loss Calculation (Simplified Max-Margin Loss)
            # We want the Expert's trajectory to have the LOWEST cost.
            expert_cost: torch.Tensor = traj_costs[expert_idx]
            
            # Find the cost of the "best" trajectory among the non-experts
            mask = torch.ones(len(traj_costs), dtype=torch.bool)
            mask[expert_idx] = False
            best_other_cost = torch.min(traj_costs[mask])
            
            # Margin Loss: we want expert_cost to be at least 0.1 lower than best_other_cost
            loss: torch.Tensor = torch.relu(expert_cost - best_other_cost + 0.1)
            
            # 4. Backward Pass: This is the BIG difference!
            # It calculates how to change the NN neurons to make 'predicted_w' better.
            loss.backward()
            optimizer.step()
            
            total_loss += float(loss.item())
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Total Loss: {total_loss:.4f}")

    print("\n--- Training Complete! ---")
    
    # Test it
    with torch.no_grad():
        test_state: torch.Tensor = torch.tensor([0.2, 0.0, 1.0], dtype=torch.float32) # Emergency
        weights: torch.Tensor = model(test_state)
        print(f"Emergency Scenario -> Predicted Weights: {weights.tolist()}")
        print("Note: Weights should now favor Deviation (Index 0) more than before.")

if __name__ == "__main__":
    train_policy()
