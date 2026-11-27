"""GLOBAL PLANNER - DQN trained on the graph map (5,000 episodes).   python global_planner.py"""
import os
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes
from stable_baselines3.common.monitor import Monitor
from env import GraphNavEnv

EPISODES = 5000
os.makedirs("models", exist_ok=True)

env = Monitor(GraphNavEnv(randomize=True))
model = DQN(
    "MlpPolicy", env,
    learning_rate=1e-3, gamma=0.99,
    buffer_size=50_000, learning_starts=500, batch_size=64,
    train_freq=4, target_update_interval=250,
    exploration_fraction=0.3, exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]), verbose=1,
)
model.learn(total_timesteps=EPISODES * 31,       # an episode is at most 31 steps
            callback=StopTrainingOnMaxEpisodes(max_episodes=EPISODES, verbose=1))
model.save("models/global_dqn")
print("Saved models/global_dqn.zip")
