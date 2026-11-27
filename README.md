# Autonomous Navigation Using Reinforcement Learning (Microsoft AirSim)

A complete RL navigation stack for a car in AirSim:

- **Global planner (DQN)**: learns the optimal route between any two nodes of the road graph (A–K).
- **Local planner v1 (PPO)**: 36-beam LiDAR, avoids static obstacles.
- **Local planner v2 (PPO)**: the same network fine-tuned with camera object detections, avoids static *and* moving obstacles.

```
Start/Goal -> DQN global path -> waypoints -> PPO local planner (LiDAR + camera detector) -> steering/throttle
```

## Files

| File | Purpose |
|---|---|
| `env.py` | `GraphNavEnv` (global map) and `AirSimNavEnv` (AirSim environment, reward as in the report) |
| `global_planner.py` | Trains the DQN (5,000 episodes) |
| `local_planner.py` | Trains PPO v1 (1,500 episodes, static) then fine-tunes to v2 (3,000 episodes, dynamic) |
| `test_model.py` | Evaluates the trained models |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

1. Add a LiDAR named `Lidar1` to the car in AirSim's `settings.json` (snippet at the top of `env.py`).
2. Put your trained detector (Ultralytics YOLO weights) at `models/detector.pt`.
3. If your map's start position is not the origin, set `GRAPH_OFFSET` / `GRAPH_SCALE` in `test_model.py`.

## Train

```bash
python global_planner.py                 # no AirSim needed
# start AirSim (car mode), then:
python local_planner.py                  # v1 then v2
python local_planner.py --stage v2 --detector models/detector.pt   # v2 only
```

## Test

```bash
python test_model.py global                           # DQN vs Dijkstra on all start/goal pairs
python test_model.py local --scenario both --runs 50  # PPO v1 vs v2 (needs AirSim)
python test_model.py full --start A --goal E          # DQN route driven by PPO v2 (needs AirSim)
```

## Observation, action and reward

- **Observation (59):** 36 LiDAR beams, heading error / distance to next waypoint / speed, and top-3 detections (class, box, confidence) plus a motion cue. v1 sets the detection part to zeros so v2 can fine-tune the same network.
- **Action:** steering in [-1, 1], throttle in [0, 1].
- **Reward (local planner):**

| Term | Condition | Value |
|---|---|---|
| Collision | Hits obstacle, episode ends | -100 |
| Obstacle proximity | LiDAR distance below threshold | -1 / step |
| Lane keeping | Car stays inside lane | +0.5 / step |
| Lane deviation | Leaves lane / off road | -2 / step |
| Progress | Moves toward next waypoint | +1 per m |
| Dynamic near-miss | Moving obstacle too close | -5 / step |
| Goal reached | Reaches destination | +100 |

PPO: γ = 0.99, learning rate 3e-4, clip ratio 0.2.

## Notes

- Simulation only; results come from a limited number of runs per scenario.
- "Lane" is defined as a 3 m corridor around the planned path.
