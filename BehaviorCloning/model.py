import torch
import torch.nn as nn

class TrajectoryPlanner(nn.Module):
    def __init__(self, input_size: int = 2, output_size: int = 20) -> None:
        super(TrajectoryPlanner, self).__init__()
        
        # Define the network structure
        # Linear layers transform the data: y = xA^T + b
        # ReLU (Rectified Linear Unit) introduces non-linearity
        
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),  # First hidden layer
            nn.ReLU(),                  # Activation function
            nn.Linear(64, 64),          # Second hidden layer
            nn.ReLU(),
            nn.Linear(64, output_size)  # Output layer
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the network.
        Input x: Batch of states [batch_size, 2]
        Output: Batch of trajectories [batch_size, 20]
        """
        return self.network(x)

if __name__ == "__main__":
    # Test the model structure
    model = TrajectoryPlanner()
    print(model)
    
    # Test with a dummy input
    dummy_input = torch.randn(1, 2) # Batch size 1, 2 features
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
