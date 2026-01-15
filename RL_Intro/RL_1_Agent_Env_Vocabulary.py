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
        """
        Logic: If I'm too far left, steer right. If too far right, steer left.
        
        WHAT IS AN OBSERVATION?
        - In RL, the 'Observation' is what the Agent SEES.
        - It is a subset of the 'State' (the true reality of the world).
        - Think of it like a camera feed: it tells you where you are, 
          but doesn't tell you everything (like what's behind the wall).
        """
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
        """
        The environment updates the physical world based on the agent's decision.
        
        WHAT IS AN ACTION?
        - An 'Action' is the DECISION made by the Agent to change the State.
        - In driving, actions are things like: Steer Left, Brake, Accelerate.
        - The set of all possible actions is called the 'Action Space'.
        """
        if action == "Steer Left":
            self.car_position_y -= 0.5
        elif action == "Steer Right":
            self.car_position_y += 0.5
        
        # 1. Calculate Reward (Feedback)
        """
        WHAT IS A REWARD?
        - A 'Reward' is the FEEDBACK signal from the Environment.
        - It tells the Agent how well it is doing (Positive = Good, Negative = Bad).
        - The Agent's entire goal is to MAXIMIZE the total reward it gets over time.
        - Think of it like a 'Score' in a video game or a 'Treat' for a puppy.
        """
        reward = 1.0 if abs(self.car_position_y) < 0.1 else -0.1

        # 2. Check for Termination (Is the game over?)
        """
        WHAT IS TERMINATION?
        - The end of the episode (Game Over).
        - In driving, this happens if the car reaches the goal or CRASHES.
        """
        done = False
        if abs(self.car_position_y) > 3.0: # If car goes too far off road
            done = True
            reward = -50.0 # TERMINATION PENALTY (CRASH!)
            print("  !!! CRASH !!! (Termination)")
        elif abs(self.car_position_y) < 0.1:
            # In a real scenario, we might terminate if we reach the goal
            pass 

        return reward, done

def run_rl_loop():
    # 1. Setup the two components
    agent = DriverAgent()
    world = DrivingEnvironment()

    print(f"--- Starting RL Loop for {agent.name} ---")
    
    for step in range(10):
        # Step A: Agent gets an Observation
        obs = world.get_observation()
        
        # Step B: Agent decides an Action
        action = agent.decide_action(obs)
        
        # Step C: Environment applies the Action and returns a Reward
        reward, done = world.apply_action(action)
        
        print(f"Step {step+1}:")
        print(f"  Observation (State): Car is at y={world.car_position_y:.1f}")
        print(f"  Agent's Decision: {action}")
        print(f"  Feedback (Reward): {reward}")
        print("-" * 30)
        
        if done:
            print("Episode Finished.")
            break
            
        time.sleep(0.5)

if __name__ == "__main__":
    run_rl_loop()
