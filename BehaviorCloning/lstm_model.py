import torch
import torch.nn as nn

class DeepTrajectoryPlanner(nn.Module):
    """
    Deep Behavior Cloning (Temporal/Recurrent):
    Uses an LSTM to remember previous states. This is crucial for:
    1. Estimating velocities of other objects.
    2. Handling partial observability.
    3. Smoother trajectories (less jitter).
    """
    def __init__(self, input_size: int = 5, hidden_size: int = 64, output_size: int = 20, num_layers: int = 2) -> None:
        super(DeepTrajectoryPlanner, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer to process sequences of states
        # batch_first=True means input shape is (batch, seq_len, input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected layer to map LSTM output to trajectory
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, sequence_length, input_size)
        
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

if __name__ == "__main__":
    # Test Deep Model (Temporal)
    # Sequence of 10 previous states
    model = DeepTrajectoryPlanner(input_size=5)
    dummy_input = torch.randn(1, 10, 5) # Batch 1, Sequence 10, Features 5
    output = model(dummy_input)
    print(f"LSTM Model Output shape: {output.shape}")
