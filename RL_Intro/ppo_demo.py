import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os

"""
RL Intro: PPO (Proximal Policy Optimization) Demo
Core Concepts:
1. Actor-Critic: Two brains. One decides (Actor), one judges (Critic).
2. Clipping: The "Seatbelt" of RL. It prevents the AI from changing its mind too fast and crashing its own learning process.
"""

class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super(ActorCritic, self).__init__()
        
        # The Actor: Decides the action (e.g., Steering angle)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Tanh() # Action output between -1 and 1
        )
        
        # The Critic: Predicts the Reward (e.g., "How good is this situation?")
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, state: torch.Tensor):
        action = self.actor(state)
        value = self.critic(state)
        return action, value

def ppo_clipping_demo() -> None:
    # Hyperparameters
    epsilon = 0.2  # The "Clipping" range (standard is 0.2)
    
    # Imagine the ratio of (New Policy / Old Policy)
    # 1.0 means no change. 1.5 means the new policy is 50% more likely to take this action.
    ratios = np.linspace(0.5, 1.5, 100)
    advantage = 1.0  # Assume the action was "Good" (+1.0 advantage)
    
    # PPO Loss Calculation: min(ratio * advantage, clipped_ratio * advantage)
    unclipped_loss = ratios * advantage
    clipped_loss = np.clip(ratios, 1 - epsilon, 1 + epsilon) * advantage
    
    ppo_loss = np.minimum(unclipped_loss, clipped_loss)

    plt.figure(figsize=(10, 6))
    plt.plot(ratios, unclipped_loss, label='Standard RL Loss (Dangerous)', color='red', linestyle='--')
    plt.plot(ratios, ppo_loss, label='PPO Clipped Loss (Safe)', color='green', linewidth=3)
    
    plt.axvline(x=1.0, color='gray', alpha=0.5, label='Old Policy (Ratio=1.0)')
    plt.fill_between(ratios, 1-epsilon, 1+epsilon, color='green', alpha=0.1, label='Safe Zone (Clip)')
    
    plt.title("PPO Clipping: The 'Seatbelt' for AI Training")
    plt.xlabel("Policy Change Ratio (New / Old)")
    plt.ylabel("Training Incentive (Loss)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_clipping_viz.png")
    plt.savefig(save_path)
    print(f"PPO Clipping visualization saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    # 1. Initialize the "Dual-Brain" Model
    model = ActorCritic(state_dim=3, action_dim=1)
    print("--- PPO Actor-Critic Architecture ---")
    print(model)
    
    # 2. Show the math of clipping
    ppo_clipping_demo()
    
    print("\n--- Why PPO is 'Proximal'? ---")
    print("In old RL, if the AI found a good action, it would try to change its logic 1000% instantly.")
    print("This often 'broke' the AI's brain (gradient explosion).")
    print("PPO says: 'You can improve, but only by 20% at a time.'")
    print("This is the 'Proximal' (Stay Close) part.")
