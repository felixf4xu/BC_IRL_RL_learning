import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Tuple

class ExpertDriver:
    def __init__(self) -> None:
        # Lane parameters
        self.LANE_1_Y: float = 0.0
        self.LANE_2_Y: float = 3.5
        
    def generate_data(self, num_samples: int = 5000, horizon: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates synthetic data for two lanes with static obstacles.
        Input: State [lateral_error, heading_error, target_lane_y, obstacle_rel_x, obstacle_rel_y]
        Output: Future Trajectory (next 'horizon' points relative to vehicle)
        """
        states = []
        trajectories = []
        
        # Define a Static Obstacle (e.g., a broken car in Lane 1)
        OBS_X = 100.0
        OBS_Y = self.LANE_1_Y
        
        # Simulate different starting conditions
        x_positions = np.linspace(0, 200, num_samples)
        
        for i, x in enumerate(x_positions):
            # Normal target lane
            target_y = self.LANE_1_Y if i % 2 == 0 else self.LANE_2_Y
            
            # --- EXPERT LOGIC: OBSTACLE AVOIDANCE ---
            # If obstacle is ahead in our lane, we MUST switch to the other lane
            dist_to_obs = OBS_X - x
            if 0 < dist_to_obs < 40.0 and target_y == OBS_Y:
                # Emergency lane change to avoid obstacle
                target_y = self.LANE_2_Y
            
            # The "Expert" is currently near the target lane
            current_y = target_y + np.random.normal(0, 0.1)
            current_yaw = np.random.normal(0, 0.02)
            
            # Calculate Errors (Features)
            lateral_error = current_y - target_y
            heading_error = current_yaw - 0.0
            heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi
            
            # Obstacle relative position (if far away, we cap it to 50m for stability)
            rel_obs_x = np.clip(OBS_X - x, -50, 50)
            rel_obs_y = OBS_Y - current_y
            
            # State now includes obstacle information
            # NOTE: We use a numpy array here instead of a Class/Struct because
            # Neural Networks require a numerical vector as input.
            # Index Mapping: 0:lat_err, 1:head_err, 2:target_y, 3:obs_x, 4:obs_y
            state = np.array([lateral_error, heading_error, target_y, rel_obs_x, rel_obs_y])
            
            future_points = []
            dt = 0.5 
            velocity = 10.0 
            
            cos_yaw = np.cos(current_yaw)
            sin_yaw = np.sin(current_yaw)
            
            # horizon = 10
            for j in range(1, horizon + 1):
                dist = velocity * j * dt
                future_x = x + dist
                
                # Expert plans to stay in the (possibly updated) target lane
                future_ref_y = target_y
                
                # Transform to Vehicle Coordinate Frame
                dx_global = future_x - x
                dy_global = future_ref_y - current_y
                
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
