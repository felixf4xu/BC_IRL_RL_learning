import gymnasium as gym
from gymnasium import spaces
import numpy as np

class DrivingEnv(gym.Env):
    """
    Custom Environment for 2-lane Autonomous Driving.
    Scenario:
    - Lane 0: y = 0.0
    - Lane 1: y = 3.5
    - State: [lateral_error, heading_error, target_lane_y]
    - Action: steering_delta (how much to change y)
    """
    def __init__(self):
        super(DrivingEnv, self).__init__()
        
        # Action space: Steering delta (-0.5 to 0.5 meters per step)
        self.action_space = spaces.Box(low=-0.5, high=0.5, shape=(1,), dtype=np.float32)
        
        # Observation space: 
        # [lateral_error, heading_error, target_lane_y]
        self.observation_space = spaces.Box(
            low=np.array([-5.0, -1.0, 0.0]), 
            high=np.array([5.0, 1.0, 3.5]), 
            dtype=np.float32
        )
        
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Start at a random lane or between lanes
        self.current_y = np.random.uniform(-0.5, 4.0)
        self.target_lane_y = np.random.choice([0.0, 3.5])
        self.heading = 0.0
        self.steps = 0
        self.max_steps = 50
        
        return self._get_obs(), {}

    def _get_obs(self):
        lateral_error = self.current_y - self.target_lane_y
        return np.array([lateral_error, self.heading, self.target_lane_y], dtype=np.float32)

    def step(self, action):
        self.steps += 1
        steering = action[0]
        
        # Update physics (Simplified)
        self.current_y += steering
        self.heading = steering # Simplified: heading is just the last steering move
        
        # Calculate Reward (Shaped)
        lateral_error = abs(self.current_y - self.target_lane_y)
        
        # 1. Main Reward: Stay close to center
        reward = -lateral_error * 2.0
        
        # 2. Comfort Reward: Don't steer too aggressively
        reward -= abs(steering) * 5.0
        
        # 3. Boundary Penalty: Don't go off road
        if self.current_y < -1.0 or self.current_y > 4.5:
            reward -= 50.0
            terminated = True
        else:
            terminated = False
            
        # Success Bonus
        if lateral_error < 0.2:
            reward += 1.0
            
        truncated = self.steps >= self.max_steps
        
        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        pass # We'll use a separate script for visualization
