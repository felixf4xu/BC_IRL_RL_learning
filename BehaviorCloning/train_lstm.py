import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from lstm_model import DeepTrajectoryPlanner
import matplotlib.pyplot as plt
import os
from typing import List, Tuple

def create_sequences(states: np.ndarray, trajs: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts flat snapshots into temporal sequences for LSTM training.
    
    If we have snapshots [s1, s2, s3, s4, s5] and seq_length=3:
    Input sequences: [[s1, s2, s3], [s2, s3, s4], [s3, s4, s5]]
    Target outputs: [t3, t4, t5] (the trajectory corresponding to the last state in sequence)
    """
    xs = []
    ys = []
    for i in range(len(states) - seq_length + 1):
        # Extract a sequence of 'seq_length' states
        x = states[i : (i + seq_length)]
        # The target is the trajectory associated with the *last* state in that sequence
        y = trajs[i + seq_length - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_lstm() -> None:
    # 1. Load Data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    states_raw: np.ndarray = np.load(os.path.join(script_dir, "expert_states.npy"))
    trajs_raw: np.ndarray = np.load(os.path.join(script_dir, "expert_trajs.npy"))
    
    # 2. Prepare Temporal Sequences
    # We use a window of 10 historical states to predict the next trajectory
    SEQ_LENGTH = 10 
    states, trajs = create_sequences(states_raw, trajs_raw, SEQ_LENGTH)
    
    print(f"Original snapshots: {len(states_raw)}")
    print(f"Sequenced data shape: {states.shape} (Samples, Window, Features)")
    
    # Convert to PyTorch tensors
    states_tensor: torch.Tensor = torch.from_numpy(states).float()
    trajs_tensor: torch.Tensor = torch.from_numpy(trajs).float()
    
    # Split into Train and Validation sets (80/20)
    dataset_size: int = len(states)
    train_size: int = int(0.8 * dataset_size)
    
    train_states: torch.Tensor = states_tensor[:train_size]
    train_targets: torch.Tensor = trajs_tensor[:train_size]
    
    val_states: torch.Tensor = states_tensor[train_size:]
    val_targets: torch.Tensor = trajs_tensor[train_size:]
    
    # 3. Initialize Model (LSTM), Loss, and Optimizer
    model = DeepTrajectoryPlanner(input_size=5, hidden_size=64, output_size=20)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 4. Training Loop
    num_epochs: int = 500 # LSTM training can be slower per epoch
    batch_size: int = 32
    
    train_losses: List[float] = []
    val_losses: List[float] = []
    
    print("Starting LSTM training...")
    
    for epoch in range(num_epochs):
        # Shuffle training sequences
        permutation = torch.randperm(train_states.size()[0])
        epoch_loss = 0.0
        
        for i in range(0, train_states.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = train_states[indices] # Shape: [batch, 10, 5]
            batch_y = train_targets[indices]
            
            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_train_loss = epoch_loss / (train_size / batch_size)
        train_losses.append(avg_train_loss)
        
        # Validation
        with torch.no_grad():
            val_outputs = model(val_states)
            val_loss = criterion(val_outputs, val_targets)
            val_losses.append(val_loss.item())
            
        if (epoch + 1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss.item():.4f}')
            
    # Save the trained model
    torch.save(model.state_dict(), os.path.join(script_dir, "lstm_trajectory_model.pth"))
    print(f"Model saved to {os.path.join(script_dir, 'lstm_trajectory_model.pth')}")
    
    # Plot loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('LSTM Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.savefig(os.path.join(script_dir, 'lstm_loss_curve.png'))
    print(f"Loss curve saved to {os.path.join(script_dir, 'lstm_loss_curve.png')}")

if __name__ == "__main__":
    train_lstm()
