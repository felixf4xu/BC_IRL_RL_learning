import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os

"""
RL Step 4: LSTM Memory Concept
Concept: Why do we need memory in driving?
1. MLP (Behavior Cloning): Sees ONLY the current frame. "I see a lane line."
2. LSTM (Time-Series): Sees a SEQUENCE of frames. "I have been drifting left for 2 seconds."
"""

class SimpleMLP(nn.Module):
    def __init__(self, input_dim=3, output_dim=1):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, output_dim=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch, sequence_length, features)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # We use the output of the LAST time step to make a decision
        last_time_step = lstm_out[:, -1, :]
        return self.fc(last_time_step)

def compare_models():
    print("--- RL Step 4: MLP vs LSTM ---")
    
    # 1. MLP Input: Just one snapshot (e.g., [lateral_error, heading, target])
    mlp_input = torch.randn(1, 3) 
    mlp = SimpleMLP()
    mlp_out = mlp(mlp_input)
    print(f"MLP Input Shape: {mlp_input.shape} (Snapshot)")
    print(f"MLP Output: {mlp_out.item():.4f}")
    
    # 2. LSTM Input: A sequence of 10 snapshots (Video)
    lstm_input = torch.randn(1, 10, 3) 
    lstm = SimpleLSTM()
    lstm_out = lstm(lstm_input)
    print(f"\nLSTM Input Shape: {lstm_input.shape} (Sequence of 10 frames)")
    print(f"LSTM Output: {lstm_out.item():.4f}")
    
    print("\nCONCLUSION:")
    print("- The MLP makes a decision based on 'Where am I right now?'")
    print("- The LSTM makes a decision based on 'What has been happening lately?'")

if __name__ == "__main__":
    compare_models()
