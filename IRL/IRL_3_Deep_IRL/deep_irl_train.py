import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List, Tuple

# ==========================================
# 1. THE DEEP REWARD NETWORK (The "Judge")
# ==========================================
class DeepRewardNet(nn.Module):
    """
    In Deep IRL, we don't define "Deviation" or "Jerk" manually.
    We give the raw (x, y) coordinates to this network, and it 
    LEARNS to output a "Cost" value.
    """
    def __init__(self) -> None:
        super(DeepRewardNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 64),   # Input: (x, y) coordinate
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)    # Output: A single "Cost" value for that point
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

# ==========================================
# 2. DATA GENERATOR (Expert vs. Random)
# ==========================================
def generate_trajectories() -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates 100 'Expert' paths (straight line at y=0)
    and 100 'Bad' paths (random wavy lines).
    """
    x = np.linspace(0, 10, 20)
    
    expert_paths = []
    bad_paths = []
    
    for _ in range(100):
        # Expert stays perfectly at y=0
        expert_y = np.zeros_like(x) + np.random.normal(0, 0.05, len(x))
        expert_paths.append(np.stack([x, expert_y], axis=1))
        
        # Bad path is random/noisy
        bad_y = np.random.uniform(-2, 2, len(x))
        bad_paths.append(np.stack([x, bad_y], axis=1))
        
    return torch.FloatTensor(np.array(expert_paths)), torch.FloatTensor(np.array(bad_paths))

# ==========================================
# 3. TRAINING LOOP (Maximum Entropy Principle)
# ==========================================
def train_deep_irl() -> None:
    reward_net = DeepRewardNet()
    optimizer = optim.Adam(reward_net.parameters(), lr=0.01)
    
    expert_trajs, bad_trajs = generate_trajectories()
    
    print("Starting Deep IRL training...")
    print("Goal: Learn that Expert points have LOW cost, and Bad points have HIGH cost.")

    for epoch in range(100):
        optimizer.zero_grad()
        
        # Calculate total cost of Expert trajectories
        # [Batch, Points, 2] -> [Batch * Points, 2]
        expert_flat = expert_trajs.view(-1, 2)
        expert_costs = reward_net(expert_flat)
        avg_expert_cost = expert_costs.mean()
        
        # Calculate total cost of Bad trajectories
        bad_flat = bad_trajs.view(-1, 2)
        bad_costs = reward_net(bad_flat)
        avg_bad_cost = bad_costs.mean()
        
        # LOSS: We want Expert Cost to be LOW and Bad Cost to be HIGH.
        # This is a simple version of the "Ranking Loss" or "Contrastive Loss"
        # Loss = (Expert_Cost - Bad_Cost + Margin)
        loss = torch.relu(avg_expert_cost - avg_bad_cost + 1.0)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Expert Cost={avg_expert_cost.item():.4f}, Bad Cost={avg_bad_cost.item():.4f}, Loss={loss.item():.4f}")

    # ==========================================
    # 4. VISUALIZATION (The Learned Cost Map)
    # ==========================================
    # Let's create a grid to see what the AI learned
    yy, xx = np.meshgrid(np.linspace(-3, 3, 50), np.linspace(0, 10, 50))
    grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    grid_tensor = torch.FloatTensor(grid_points)
    
    with torch.no_grad():
        costs = reward_net(grid_tensor).numpy().reshape(50, 50)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, costs, cmap='RdYlGn_r') # Red = High Cost, Green = Low Cost
    plt.colorbar(label='Learned Cost')
    plt.plot([0, 10], [0, 0], 'w--', linewidth=2, label='Expert Path (y=0)')
    plt.title("Deep IRL: Learned Cost Map (Heatmap)\nThe AI 'discovered' that y=0 is the best area!")
    plt.xlabel("X (Forward)")
    plt.ylabel("Y (Lateral)")
    plt.legend()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(script_dir, 'learned_cost_map.png'))
    print(f"\nTraining complete! Cost map saved to {os.path.join(script_dir, 'learned_cost_map.png')}")

if __name__ == "__main__":
    train_deep_irl()
