import torch
import torch.nn as nn

"""
RL Step 10: The Relationship between LSTM and PPO
- PPO is the ALGORITHM (The Coach): It decides HOW to learn from rewards.
- LSTM is the ARCHITECTURE (The Brain): It decides HOW to process information.

In complex driving, we often put an LSTM INSIDE a PPO agent.
"""

class PPO_LSTM_Agent(nn.Module):
    """
    A PPO Agent where the Actor and Critic share an LSTM 'Brain'.
    """
    def __init__(self, input_dim=3, hidden_dim=64, action_dim=1):
        super(PPO_LSTM_Agent, self).__init__()
        
        # 1. The Shared Memory (LSTM)
        # This part processes the sequence of frames
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        
        # 2. The Actor (Policy)
        # Decides what to do based on the LSTM's memory
        self.actor = nn.Linear(hidden_dim, action_dim)
        
        # 3. The Critic (Value)
        # Predicts the reward based on the LSTM's memory
        self.critic = nn.Linear(hidden_dim, 1)
        
    def forward(self, sequence, hidden_state=None):
        """
        sequence: (batch, time_steps, features)
        """
        # LSTM processes the sequence
        lstm_out, hidden_state = self.lstm(sequence, hidden_state)
        
        # We take the features from the LAST time step
        last_time_step_features = lstm_out[:, -1, :]
        
        # Actor: "Based on what I remember, I will steer X degrees"
        action_mean = self.actor(last_time_step_features)
        
        # Critic: "Based on what I remember, I expect a reward of Y"
        value = self.critic(last_time_step_features)
        
        return action_mean, value, hidden_state

def explain_relationship():
    print("--- RL Step 10: Relationship: LSTM vs PPO ---")
    print("1. ROLE DIFFERENTIATION:")
    print("   - PPO = The Learning Strategy (The 'How')")
    print("   - LSTM = The Neural Network Structure (The 'What')")
    print("\n2. WHY COMBINE THEM?")
    print("   - Standard PPO is 'Forgetful'. It only sees the current frame.")
    print("   - By using an LSTM brain, PPO can learn strategies that require memory.")
    print("   - Example: 'If I saw a car 1 second ago in my blind spot, I should not change lanes now.'")
    
    # Simulate a PPO Agent with an LSTM Brain
    agent = PPO_LSTM_Agent()
    
    # 10 frames of driving data
    input_data = torch.randn(1, 10, 3) 
    
    action, value, _ = agent(input_data)
    
    print(f"\n3. CODE EXECUTION:")
    print(f"   - PPO Agent received a sequence of 10 frames.")
    print(f"   - LSTM 'Brain' processed the sequence.")
    print(f"   - PPO Actor suggested steering: {action.item():.4f}")
    print(f"   - PPO Critic predicted state value: {value.item():.4f}")

if __name__ == "__main__":
    explain_relationship()
