import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Tuple

class ExpertDriver:
    def __init__(self) -> None:
        # Path parameters (Sine wave)
        self.amplitude: float = 2.0
        self.wavelength: float = 50.0
        
    def get_reference_point(self, x: float) -> Tuple[float, float]:
        """Returns the y and yaw of the reference path at x."""
        y = self.amplitude * np.sin(2 * np.pi * x / self.wavelength)
        dy_dx = self.amplitude * (2 * np.pi / self.wavelength) * np.cos(2 * np.pi * x / self.wavelength)
        yaw = np.arctan(dy_dx)
        return y, yaw

    def generate_data(self, num_samples: int = 1000, horizon: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates synthetic data.
        Input: State [lateral_error, heading_error]
        Output: Future Trajectory (next 'horizon' points relative to vehicle)
        """
        states = []
        trajectories = []
        
        # Simulate different starting conditions
        x_positions = np.linspace(0, 200, num_samples)
        
        for x in x_positions:
            # 1. Get Ideal State (Reference)
            ref_y, ref_yaw = self.get_reference_point(x)
            
            # 2. Add some random noise to simulate "imperfect" current state
            # The "Expert" knows how to recover from these small errors
            current_y = ref_y + np.random.normal(0, 0.2)
            current_yaw = ref_yaw + np.random.normal(0, 0.1)
            
            # Calculate Errors (Features)
            lateral_error = current_y - ref_y
            heading_error = current_yaw - ref_yaw
            
            # Normalize heading error to [-pi, pi]
            heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi
            
            state = np.array([lateral_error, heading_error])
            
            # 3. Generate "Ground Truth" Future Trajectory
            # The expert plans to return to the path smoothly.
            # For simplicity, let's assume the expert just follows the reference path perfectly from the current x forward.
            # In a real scenario, this would be a planner output.
            
            future_points = []
            dt = 0.5 # time step
            velocity = 10.0 # m/s constant speed
            
            # Current vehicle frame
            cos_yaw = np.cos(current_yaw)
            sin_yaw = np.sin(current_yaw)
            
            for i in range(1, horizon + 1):
                # Future global position if we followed the path perfectly
                # (Approximation: we look ahead on the x-axis)
                dist = velocity * i * dt
                future_x = x + dist * np.cos(ref_yaw) # Simple projection
                future_ref_y, _ = self.get_reference_point(future_x)
                
                # Transform to Vehicle Coordinate Frame
                dx_global = future_x - x
                dy_global = future_ref_y - current_y
                
                # Rotation matrix (Global to Vehicle)
                # x_local = dx * cos + dy * sin
                # y_local = -dx * sin + dy * cos
                x_local = dx_global * cos_yaw + dy_global * sin_yaw
                y_local = -dx_global * sin_yaw + dy_global * cos_yaw
                
                future_points.extend([x_local, y_local])
                
            states.append(state)
            trajectories.append(future_points)
            
        return np.array(states), np.array(trajectories)

if __name__ == "__main__":
    driver = ExpertDriver()
    states, trajs = driver.generate_data()
    print(f"Generated {len(states)} samples.")
    print(f"State shape: {states.shape}")
    print(f"Trajectory shape: {trajs.shape}")
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Save data
    np.save(os.path.join(script_dir, "expert_states.npy"), states)
    np.save(os.path.join(script_dir, "expert_trajs.npy"), trajs)
    print("Data saved to .npy files")
