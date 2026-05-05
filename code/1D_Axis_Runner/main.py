import argparse                     # To show progress
import time                         # To add sleep time for live
from pathlib import Path            # To process file paths

import gymnasium as gym             # Standard RL environment
import numpy as np                  # Matrix calculation
from stable_baselines3 import PPO   # Algorithm to be used

# Resolve the directory of this script so we can save/load the model locally inside this folder
SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "ppo_line_agent"


class LineEnv(gym.Env):
    def __init__(self):
        super().__init__()
        
        # 2 discrete actions: 0=Left, 1=Right
        self.action_space = gym.spaces.Discrete(2)
        
        # 1D Axis from -10 to 10
        # shape = 1 means single value
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)
        
        # Initialise position
        self.agent_pos = 0

    def step(self, action):
        # Apply action
        if action == 0:
            self.agent_pos -= 1
        elif action == 1:
            self.agent_pos += 1
            
        # Bound the position
        self.agent_pos = np.clip(self.agent_pos, -10, 10)
        
        # Check if target is reached
        terminated = bool(self.agent_pos == 0)
        
        # Calculate reward: small penalty for each step, reward for reaching goal
        reward = 1.0 if terminated else -0.1
        
        # Returns: new state; reward; is it finished; extra information
        return np.array([self.agent_pos], dtype=np.float32), reward, terminated, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start position from -10 to 10 inclusive
        self.agent_pos = self.np_random.integers(-10, 11)
        return np.array([self.agent_pos], dtype=np.float32), {}
        
    def render(self):
        # 1D Axis from -10 to 10
        line = ['.'] * 21
        line[10] = 'T'  # Target is always at 0 (index 10)
        
        agent_idx = int(self.agent_pos + 10)
        if agent_idx == 10:
            line[agent_idx] = 'X'  # Agent reached target
        else:
            line[agent_idx] = 'A'  # Agent's current position
            
        print(f"Axis: [{''.join(line)}] Pos: {self.agent_pos}")


def train():
    # Training RL Model
    env = LineEnv()
    model = PPO("MlpPolicy", env, verbose=1)    # Multi-Layer Perception is nice for simple value states
    print("Training model...")
    model.learn(total_timesteps=5000)   # How many steps to be trained
    # Save the model and tell user where it is
    model.save(MODEL_PATH)
    print(f"Model successfully saved to {MODEL_PATH}.zip")


def play():
    # Use Trained Model to Play
    env = LineEnv()     # Load environment
    
    # Error handle: if the model not exist
    if not Path(f"{MODEL_PATH}.zip").exists():
        print("Error: Trained model not found! Please run in 'train' mode first.")
        return

    # Load the model
    model = PPO.load(MODEL_PATH, env=env)
    
    # Initialise observation
    obs, _info = env.reset()
    
    print("Starting AI play...")
    env.render()
    for i in range(20):
        action, _states = model.predict(obs, deterministic=True)    # Receive predicted action from model
        obs, reward, terminated, truncated, _info = env.step(action)
        env.render()    # Return updated observation to model
        time.sleep(0.5)  # Add a slight delay to make the AI's moves visible
        if terminated or truncated:
            print("Goal reached by AI!")
            break


def human():
    # Human player mode
    # Load environment
    env = LineEnv()
    
    # Initialise observation
    obs, _info = env.reset()
    
    # Visualise and hints
    print("Starting human play...")
    print("Controls: 'a' for Left, 'd' for Right, 'q' to Quit.")
    env.render()
    
    while True:
        user_input = input("Your move (a/d/q): ").strip().lower()
        
        # Quit Process
        if user_input == 'q':
            print("Quitting human play.")
            break
        # Move Process
        elif user_input in ['a', 'd']:
            action = 0 if user_input == 'a' else 1
            obs, reward, terminated, truncated, _info = env.step(action)
            env.render()
            
            if terminated or truncated:
                print("Goal reached! You win!")
                break
        else:
            print("Invalid input. Please use 'a', 'd', or 'q'.")

# Main Entrance
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1D Axis Runner Example")
    parser.add_argument("--mode", type=str, choices=["train", "play", "human"], required=True, help="Mode to execute.")
    args = parser.parse_args()

    if args.mode == "train":
        train()
    elif args.mode == "play":
        play()
    elif args.mode == "human":
        human()