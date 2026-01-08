import numpy as np
import time

# --- THE SIMULATOR ---
# Notice: There is NO "Expert Data" here.
# There is only a "Reward" for success and a "Penalty" for crashing.

class DrivingSimulator:
    def __init__(self):
        # Target is at 0.0 (center of lane)
        # Anything > 1.0 or < -1.0 is a "Crash" (the wall)
        self.boundary = 1.0
        
    def run_simulation(self, weight_deviation):
        """
        AI tries to drive with a certain 'weight'.
        Returns a REWARD based on the outcome.
        """
        # Imagine the AI's steering decision is based on its weight
        # If weight is too low, it drifts into the wall.
        if weight_deviation < 0.5:
            # Result: CRASH!
            return -100.0  # Big Penalty (Negative Reward)
        else:
            # Result: SUCCESS!
            return 10.0    # Positive Reward
            
def rl_training_loop():
    sim = DrivingSimulator()
    
    # AI starts with a random, bad guess
    ai_weight = 0.1 
    learning_rate = 0.05
    
    print("--- Level 4: RL Self-Discovery Training ---")
    print("Goal: Learn to drive without any Human Expert data.")
    print(f"Starting Weight: {ai_weight:.2f}")
    
    for attempt in range(1, 11):
        # 1. AI "Plays the game" (Self-Discovery)
        reward = sim.run_simulation(ai_weight)
        
        if reward > 0:
            print(f"Attempt {attempt}: Reward {reward}! SUCCESS. (Weight: {ai_weight:.2f})")
            print("AI learned the safe zone on its own.")
            break
        else:
            print(f"Attempt {attempt}: Reward {reward}. CRASH! (Weight: {ai_weight:.2f})")
            
            # 2. Update based on "Pain"
            # Since reward was negative, the AI "explores" by changing its weight.
            # (In real RL, this is done via Policy Gradients)
            ai_weight += learning_rate * 5 # AI tries something different
            
    print("\nTraining Complete.")
    print(f"Final learned weight: {ai_weight:.2f}")

if __name__ == "__main__":
    rl_training_loop()
