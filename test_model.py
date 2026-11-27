"""
test_model.py - evaluate the trained models.

  python test_model.py global                          # DQN vs Dijkstra on all start/goal pairs (no AirSim needed)
  python test_model.py local --scenario both --runs 50 # PPO v1 vs v2 in AirSim (Table 4 style)
  python test_model.py full --start A --goal E         # DQN route -> PPO v2 driving it in AirSim
"""
import argparse
import heapq
import itertools
import numpy as np
from stable_baselines3 import DQN, PPO
from env import GraphNavEnv

# graph (x, y) -> AirSim world (x, y). Adjust to your map's start position.
GRAPH_OFFSET, GRAPH_SCALE = (0.0, 0.0), 1.0


# ------------------------------------------------------------------ global planner
def plan(model, env, start, goal):
    """Roll out the DQN greedily; returns [start, ..., goal] or None."""
    obs, _ = env.reset(options={"start": start, "goal": goal})
    path = [start]
    for _ in range(31):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))
        cur = env.current
        path = path[: path.index(cur) + 1] if cur in path else path + [cur]   # erase loops
        if cur == goal:
            return path
        if done:
            break
    return None


def dijkstra(env, start, goal):
    dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal:
            break
        if d > dist.get(u, np.inf):
            continue
        for v in env.graph[u]:
            w = np.linalg.norm(np.array(env.coords[u]) - np.array(env.coords[v]))
            if d + w < dist.get(v, np.inf):
                dist[v], prev[v] = d + w, u
                heapq.heappush(pq, (d + w, v))
    return dist[goal]


def length(env, path):
    pts = np.array([env.coords[n] for n in path], float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def test_global(a):
    model, env = DQN.load(a.global_model), GraphNavEnv(randomize=False)
    pairs = list(itertools.permutations(env.nodes, 2))
    ok = opt = 0
    for s, g in pairs:
        path = plan(model, env, s, g)
        if path is None:
            print(f"  FAIL {s}->{g}")
            continue
        ok += 1
        opt += length(env, path) <= dijkstra(env, s, g) + 1e-6
    print(f"\nGlobal planner (DQN), {len(pairs)} start/goal pairs")
    print(f"  reaches goal : {ok}/{len(pairs)} ({100 * ok / len(pairs):.1f}%)")
    print(f"  optimal path : {opt}/{len(pairs)} ({100 * opt / len(pairs):.1f}%)  [vs Dijkstra]")
    demo = plan(model, env, "A", "E")
    print("  example A->E :", " -> ".join(demo) if demo else "failed")


# ------------------------------------------------------------------ local planner
def rollout(model_path, scenario, runs, detector=None, waypoints=None, teleport=False):
    from env import AirSimNavEnv
    model = PPO.load(model_path)
    env = AirSimNavEnv(scenario=scenario, detector=detector, waypoints=waypoints, teleport_to_start=teleport)
    res = dict(success=0, collision=0, timeout=0)
    for i in range(runs):
        obs, _ = env.reset(seed=1000 + i)          # same scenarios for v1 and v2
        done, info = False, {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        for k in res:
            res[k] += int(bool(info.get(k)))
    env.close()
    return res


def fmt(r, n):
    return f"{100 * r['success'] / n:5.1f}% ({r['success']}/{n})  [collisions {r['collision']}, timeouts {r['timeout']}]"


def test_local(a):
    from env import ObstacleDetector
    det = ObstacleDetector(a.detector)
    scenarios = ["static", "dynamic"] if a.scenario == "both" else [a.scenario]
    print(f"\nLocal planner ({a.runs} runs per scenario)")
    for sc in scenarios:
        print(f"  {sc:8s} v1 (LiDAR)           : {fmt(rollout(a.v1, sc, a.runs), a.runs)}")
        print(f"  {sc:8s} v2 (LiDAR + camera)  : {fmt(rollout(a.v2, sc, a.runs, detector=det), a.runs)}")


# ------------------------------------------------------------------ full stack
def test_full(a):
    from env import ObstacleDetector
    model, env = DQN.load(a.global_model), GraphNavEnv(randomize=False)
    path = plan(model, env, a.start, a.goal)
    if path is None:
        print("Global planner failed to find a route.")
        return
    print("Global route:", " -> ".join(path), f"({length(env, path):.0f} m)")
    wps = [(env.coords[n][0] * GRAPH_SCALE + GRAPH_OFFSET[0],
            env.coords[n][1] * GRAPH_SCALE + GRAPH_OFFSET[1]) for n in path]
    sc = "mixed" if a.scenario == "both" else a.scenario
    res = rollout(a.v2, sc, a.runs, ObstacleDetector(a.detector), wps, teleport=True)
    print(f"Full stack, {sc} obstacles: {fmt(res, a.runs)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["global", "local", "full"])
    p.add_argument("--global_model", default="models/global_dqn")
    p.add_argument("--v1", default="models/local_ppo_v1")
    p.add_argument("--v2", default="models/local_ppo_v2")
    p.add_argument("--detector", default="models/detector.pt")
    p.add_argument("--scenario", default="both", choices=["static", "dynamic", "mixed", "both"])
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--start", default="A")
    p.add_argument("--goal", default="E")
    a = p.parse_args()
    {"global": test_global, "local": test_local, "full": test_full}[a.mode](a)
