import torch
import torch.nn as nn

class TrajectoryPlanner(nn.Module):
    """
    Shallow Behavior Cloning:
    A simple Multi-Layer Perceptron (MLP) that maps current state to action.
    This assumes the current state is 'Markovian' (contains all info needed to decide).
    """
    def __init__(self, input_size: int = 5, output_size: int = 20) -> None:
        super(TrajectoryPlanner, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

if __name__ == "__main__":
    # Test Shallow Model
    model = TrajectoryPlanner(input_size=5)
    dummy_input = torch.randn(1, 5) 
    output = model(dummy_input)
    print(f"MLP Model Output shape: {output.shape}")
