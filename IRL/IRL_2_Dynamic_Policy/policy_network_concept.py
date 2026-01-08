import numpy as np
import torch
import torch.nn as nn
from typing import List

# This is a conceptual example of a "Policy Network" (Level 3 IRL)
# Instead of learning fixed weights [w1, w2], we learn a model that
# outputs the weights based on the current situation (State).

class WeightPolicyNetwork(nn.Module):
    def __init__(self, input_size: int = 3, output_size: int = 2) -> None:
        """
        input_size: [Traffic_Density, Is_Raining, Is_Emergency]
        output_size: [Weight_Deviation, Weight_Comfort]
        """
        super(WeightPolicyNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, output_size),
            nn.Softmax(dim=-1) # Ensure weights sum to 1.0 for stability
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def demo_policy() -> None:
    model: WeightPolicyNetwork = WeightPolicyNetwork()
    
    # Example States: [Traffic(0-1), Rain(0/1), Emergency(0/1)]
    scenarios: List[torch.Tensor] = [
        torch.tensor([0.1, 0.0, 0.0], dtype=torch.float32), # Sunny, Empty Highway
        torch.tensor([0.9, 1.0, 0.0], dtype=torch.float32), # Heavy Rain, Dense Traffic
        torch.tensor([0.2, 0.0, 1.0], dtype=torch.float32)  # EMERGENCY Obstacle!
    ]
    labels: List[str] = ["Sunny Highway", "Heavy Rain", "Emergency!"]
    
    print("--- Level 3: Policy Network Output ---")
    for i, state in enumerate(scenarios):
        # In real life, the model is trained via IRL to predict these weights
        # Here we just show the concept of state -> weights
        predicted_weights: torch.Tensor = model(state)
        w_dev: float = float(predicted_weights[0])
        w_com: float = float(predicted_weights[1])
        
        print(f"Scenario: {labels[i]}")
        print(f"  Input State: {state.tolist()}")
        print(f"  AI Predicted Weights -> Deviation: {w_dev:.2f}, Comfort: {w_com:.2f}")
        print("-" * 30)

if __name__ == "__main__":
    demo_policy()
