import time

"""
RL Concept: The Agent vs. The Environment
- Agent: The 'Brain' (Decides WHAT to do)
- Environment: The 'Body/World' (Carries out the action and gives FEEDBACK)
"""

class DriverAgent:
    """The Agent (The AI Brain)"""
    def __init__(self):
        self.name = "AI_Driver"

    def decide_action(self, observation):
        """Logic: If I'm too far left, steer right. If too far right, steer left."""
        lateral_error = observation['lateral_error']
        
        if lateral_error > 0.5:
            return "Steer Left"
        elif lateral_error < -0.5:
            return "Steer Right"
        else:
            return "Go Straight"

class DrivingEnvironment:
    """The Environment (The World)"""
    def __init__(self):
        self.car_position_y = 2.0 # Car starts off-center
        self.target_y = 0.0

    def get_observation(self):
        """The environment tells the agent what is happening."""
        return {'lateral_error': self.car_position_y - self.target_y}

    def apply_action(self, action):
        """The environment updates the physical world based on the agent's decision."""
        if action == "Steer Left":
            self.car_position_y -= 0.5
        elif action == "Steer Right":
            self.car_position_y += 0.5
        
        # Give a reward (Feedback)
        reward = 1.0 if abs(self.car_position_y) < 0.1 else -0.1
        return reward

def run_rl_loop():
    # 1. Setup the two components
    agent = DriverAgent()
    world = DrivingEnvironment()

    print(f"--- Starting RL Loop for {agent.name} ---")
    
    for step in range(5):
        # Step A: Agent gets an Observation
        obs = world.get_observation()
        
        # Step B: Agent decides an Action
        action = agent.decide_action(obs)
        
        # Step C: Environment applies the Action and returns a Reward
        reward = world.apply_action(action)
        
        print(f"Step {step+1}:")
        print(f"  Observation (State): Car is at y={world.car_position_y:.1f}")
        print(f"  Agent's Decision: {action}")
        print(f"  Feedback (Reward): {reward}")
        print("-" * 30)
        time.sleep(0.5)

if __name__ == "__main__":
    run_rl_loop()
