import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os

"""
Pure PyTorch PPO: "Lane Keeping" Task
Task: The car is at a random 'y' position. It must learn to reach y=0.0.
This script works without any external RL libraries (like Stable Baselines3).
"""

class ActorCritic(nn.Module):
    def __init__(self) -> None:
        super(ActorCritic, self).__init__()
        # Actor: Decides movement (-1 to +1)
        self.actor = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh() 
        )
        # Critic: Evaluates the state
        self.critic = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor):
        return self.actor(x), self.critic(x)

def train_pure_ppo() -> None:
    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    
    # Storage for logs
    history_reward = []
    
    print("Starting PPO Training (Pure PyTorch)...")
    
    for epoch in range(100):
        # 1. Collect "Experiences" (Trial and Error)
        states, actions, rewards, old_log_probs = [], [], [], []
        
        state = np.random.uniform(-2.0, 2.0) # Random start position
        
        for step in range(10): # 10 steps per "drive"
            state_tensor = torch.FloatTensor([[state]])
            action_mean, value = model(state_tensor)
            
            # Simple exploration: Add a bit of noise to the action
            action = action_mean.item() + np.random.normal(0, 0.1)
            
            # Calculate Reward (Shaped: closer to 0 is better)
            reward = -abs(state) 
            
            # Record
            states.append([state])
            actions.append([action])
            rewards.append(reward)
            
            # Update state (Car moves based on action)
            state += action
            state = np.clip(state, -3.0, 3.0)
        
        # 2. PPO Update Logic (The "Brain" update)
        states_t = torch.FloatTensor(states)
        actions_t = torch.FloatTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        
        # Calculate loss (Simplified PPO)
        action_means, values = model(states_t)
        
        # Critic Loss: How well did we predict the reward?
        critic_loss = nn.MSELoss()(values.squeeze(), rewards_t)
        
        # Actor Loss: Encourage actions that lead to higher rewards
        # (In real PPO, we use the Clipping formula here)
        actor_loss = -(action_means.squeeze() * rewards_t).mean()
        
        loss = actor_loss + 0.5 * critic_loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        history_reward.append(np.sum(rewards))
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/100 | Avg Reward: {np.mean(history_reward[-20:]):.2f}")

    # Plot results
    plt.figure(figsize=(8, 4))
    plt.plot(history_reward)
    plt.title("PPO Learning Curve: Self-Discovery of Lane Keeping")
    plt.xlabel("Training Epochs")
    plt.ylabel("Total Reward (Higher is Better)")
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pure_ppo_learning_curve.png")
    plt.savefig(save_path)
    print(f"\nTraining Complete! Learning curve saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    train_pure_ppo()
