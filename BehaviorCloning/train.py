import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from mlp_model import TrajectoryPlanner
import matplotlib.pyplot as plt
import os
from typing import List

def train() -> None:
    # 1. Load Data
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    states: np.ndarray = np.load(os.path.join(script_dir, "expert_states.npy"))
    trajs: np.ndarray = np.load(os.path.join(script_dir, "expert_trajs.npy"))
    
    # Convert to PyTorch tensors (float32 is standard for DL)
    states_tensor: torch.Tensor = torch.from_numpy(states).float()
    trajs_tensor: torch.Tensor = torch.from_numpy(trajs).float()
    
    # Split into Train and Validation sets (80/20)
    dataset_size: int = len(states)
    train_size: int = int(0.8 * dataset_size)
    
    train_states: torch.Tensor = states_tensor[:train_size]
    train_targets: torch.Tensor = trajs_tensor[:train_size]
    
    val_states: torch.Tensor = states_tensor[train_size:]
    val_targets: torch.Tensor = trajs_tensor[train_size:]
    
    # 2. Initialize Model, Loss, and Optimizer
    model: TrajectoryPlanner = TrajectoryPlanner()
    criterion: nn.MSELoss = nn.MSELoss() # Mean Squared Error Loss
    optimizer: optim.Adam = optim.Adam(model.parameters(), lr=0.001)
    
    # 3. Training Loop
    num_epochs: int = 1000
    batch_size: int = 32
    
    train_losses: List[float] = []
    val_losses: List[float] = []
    
    print("Starting training...")
    
    for epoch in range(num_epochs):
        # Shuffle training data
        permutation: torch.Tensor = torch.randperm(train_states.size()[0])
        
        epoch_loss: float = 0.0
        
        # Mini-batch training
        for i in range(0, train_states.size()[0], batch_size):
            indices: torch.Tensor = permutation[i:i+batch_size]
            batch_x: torch.Tensor = train_states[indices]
            batch_y: torch.Tensor = train_targets[indices]
            
            # Forward pass
            outputs: torch.Tensor = model(batch_x)
            
            # DIFFERENCE FROM IRL: 
            # Behavior Cloning (BC) directly compares the 'outputs' (predicted trajectory) 
            # with the 'batch_y' (expert trajectory). It's "Copying the Action".
            loss: torch.Tensor = criterion(outputs, batch_y) 
            
            # Backward pass and optimization
            optimizer.zero_grad() # Clear gradients from previous step
            loss.backward()       # Compute gradients
            optimizer.step()      # Update weights
            
            epoch_loss += loss.item()
            
        avg_train_loss: float = epoch_loss / (train_size / batch_size)
        train_losses.append(avg_train_loss)
        
        # Validation
        with torch.no_grad(): # No need to compute gradients for validation
            val_outputs: torch.Tensor = model(val_states)
            val_loss: torch.Tensor = criterion(val_outputs, val_targets)
            val_losses.append(val_loss.item())
            
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss.item():.4f}')
            
    # Save the trained model using absolute path
    torch.save(model.state_dict(), os.path.join(script_dir, "trajectory_model.pth"))
    print(f"Model saved to {os.path.join(script_dir, 'trajectory_model.pth')}")
    
    # Plot loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.savefig(os.path.join(script_dir, 'loss_curve.png'))
    print(f"Loss curve saved to {os.path.join(script_dir, 'loss_curve.png')}")

if __name__ == "__main__":
    train()
