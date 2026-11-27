"""
LOCAL PLANNER - PPO.
  v1 : LiDAR (36 beams), static obstacles, 1,500 episodes.
  v2 : SAME network fine-tuned with LiDAR + camera detections and moving obstacles, 3,000 episodes.

  Start AirSim first.
  python local_planner.py                      # v1 then v2
  python local_planner.py --stage v1
  python local_planner.py --stage v2 --detector models/detector.pt
"""
import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes
from stable_baselines3.common.monitor import Monitor
from env import AirSimNavEnv, ObstacleDetector, MAX_STEPS

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["v1", "v2", "all"], default="all")
ap.add_argument("--detector", default="models/detector.pt", help="your existing object-detector weights")
ap.add_argument("--v1_episodes", type=int, default=1500)
ap.add_argument("--v2_episodes", type=int, default=3000)
a = ap.parse_args()
os.makedirs("models", exist_ok=True)


def train(model, episodes, out, env):
    model.learn(total_timesteps=episodes * MAX_STEPS,
                callback=StopTrainingOnMaxEpisodes(max_episodes=episodes, verbose=1))
    model.save(out)
    env.close()
    print(f"Saved {out}.zip")


if a.stage in ("v1", "all"):
    env = Monitor(AirSimNavEnv(scenario="static", detector=None))          # LiDAR only
    model = PPO("MlpPolicy", env, gamma=0.99, learning_rate=3e-4, clip_range=0.2,
                n_steps=2048, batch_size=64, n_epochs=10,
                policy_kwargs=dict(net_arch=[128, 128]), verbose=1)
    train(model, a.v1_episodes, "models/local_ppo_v1", env)

if a.stage in ("v2", "all"):
    det = ObstacleDetector(a.detector)
    env = Monitor(AirSimNavEnv(scenario="mixed", detector=det))            # LiDAR + camera, moving obstacles
    model = PPO.load("models/local_ppo_v1", env=env,
                     custom_objects={"learning_rate": 3e-4, "clip_range": 0.2})
    train(model, a.v2_episodes, "models/local_ppo_v2", env)
