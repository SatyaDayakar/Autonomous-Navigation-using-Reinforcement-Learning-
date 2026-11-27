"""
env.py - both environments of the project.

1) GraphNavEnv   : your map (nodes A-K). Used by the DQN GLOBAL planner.
2) AirSimNavEnv  : AirSim car environment. Used by the PPO LOCAL planner (v1 and v2).
                   Reward function = Table 3 of the report.

AirSim settings.json must contain a LiDAR named "Lidar1" on the car, e.g.
  "Vehicles": {"PhysXCar": {"VehicleType": "PhysXCar", "Sensors": {"Lidar1": {
      "SensorType": 6, "Enabled": true, "NumberOfChannels": 8, "Range": 20,
      "PointsPerSecond": 20000, "RotationsPerSecond": 10,
      "VerticalFOVUpper": 10, "VerticalFOVLower": -10, "X": 0, "Y": 0, "Z": -1,
      "DataFrame": "SensorLocalFrame"}}}}
"""
import math
import time
import uuid
import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import airsim
except ImportError:          # global planner training does not need AirSim
    airsim = None


# =====================================================================
# 1) GLOBAL PLANNER ENVIRONMENT (graph map)
# =====================================================================
class GraphNavEnv(gym.Env):
    def __init__(self, randomize=True):
        super().__init__()
        self.randomize = randomize     # random start/goal so the DQN learns ANY start->goal route

        self.nodes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}

        self.coords = {
            "A": (-127, -127), "B": (-127, 0), "C": (-127, 127),
            "D": (0, 127), "E": (127, 127), "F": (127, 0),
            "G": (127, -127), "H": (81, -127), "I": (0, -127),
            "J": (0, 0), "K": (81, 0)
        }

        self.graph = {
            "A": ["B", "I"],
            "B": ["A", "C", "J"],
            "C": ["B", "D"],
            "D": ["C", "E", "J"],
            "E": ["D", "F"],
            "F": ["E", "G", "K"],
            "G": ["F", "H"],
            "H": ["G", "I", "K"],
            "I": ["H", "A", "J"],
            "J": ["I", "K", "D", "B"],
            "K": ["H", "F", "J"]
        }

        self.max_actions = 4
        self.action_space = spaces.Discrete(self.max_actions)
        # observation = one-hot(current node) + one-hot(goal node)
        n = len(self.nodes)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(2 * n,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "start" in options and "goal" in options:
            self.start, self.goal = options["start"], options["goal"]
        elif self.randomize:
            self.start = self.nodes[int(self.np_random.integers(len(self.nodes)))]
            self.goal = self.start
            while self.goal == self.start:
                self.goal = self.nodes[int(self.np_random.integers(len(self.nodes)))]
        else:
            self.start, self.goal = self.nodes[0], self.nodes[4]

        self.current = self.start
        self.visited = set()
        self.steps = 0
        return self._get_obs(), {}

    def _get_obs(self):
        n = len(self.nodes)
        obs = np.zeros(2 * n, dtype=np.float32)
        obs[self.node_to_idx[self.current]] = 1.0
        obs[n + self.node_to_idx[self.goal]] = 1.0
        return obs

    def step(self, action):
        self.steps += 1
        neighbors = self.graph[self.current]

        # Invalid action
        if action >= len(neighbors):
            next_node = self.current
            reward = -3
        else:
            next_node = neighbors[action]
            reward = -1

        # Loop penalty
        if next_node in self.visited:
            reward -= 5

        # Distance shaping (NOT BFS)
        curr = np.array(self.coords[self.current])
        nxt = np.array(self.coords[next_node])
        goal = np.array(self.coords[self.goal])
        reward += (np.linalg.norm(curr - goal) - np.linalg.norm(nxt - goal)) * 0.1

        self.current = next_node
        self.visited.add(self.current)

        done = False
        if self.current == self.goal:
            reward += 100
            done = True
        if self.steps > 30:
            done = True

        return self._get_obs(), reward, done, False, {}


# =====================================================================
# 2) LOCAL PLANNER ENVIRONMENT (AirSim)
# =====================================================================
# --- sensing / episode settings
N_BEAMS, LIDAR_RANGE, LIDAR_NAME = 36, 20.0, "Lidar1"
GROUND_Z = 0.5                 # LiDAR points lower than this (sensor frame) are ground -> ignored
N_DET, DET_FEATS = 3, 3 * 6 + 2    # top-3 boxes x (cls,cx,cy,w,h,conf) + (d_cx, d_area)
OBS_DIM = N_BEAMS + 3 + DET_FEATS  # LiDAR + [heading err, dist to waypoint, speed] + detections
STEP_DT, MAX_STEPS = 0.1, 600
PATH_LEN, WP_SPACING, WP_TOL = 60.0, 10.0, 4.0
MAX_THROTTLE = 0.6

# --- REWARD FUNCTION (Table 3 of the report)
R_COLLISION   = -100.0   # hits obstacle; episode ends
R_PROXIMITY   = -1.0     # LiDAR distance below threshold, per step
PROX_THRESH   = 3.0
R_LANE_KEEP   = +0.5     # car stays inside lane, per step
R_LANE_DEV    = -2.0     # leaves lane / off road, per step
LANE_HALF_W   = 3.0      # lane = 3 m corridor around the global path
R_PROGRESS    = +1.0     # per metre moved toward next waypoint
R_NEAR_MISS   = -5.0     # moving obstacle too close, per step
NEAR_MISS_D   = 4.0
R_GOAL        = +100.0   # reaches destination


class ObstacleDetector:
    """Wraps your already-trained camera detector (Ultralytics YOLO .pt weights)."""

    def __init__(self, weights, conf=0.35, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.n_cls = max(len(self.model.names), 1)

    def __call__(self, frame):
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy, cf, cls = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
        return [(*b, c, k) for b, c, k in zip(xyxy, cf, cls)]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class AirSimNavEnv(gym.Env):
    """
    scenario : "static" | "dynamic" | "mixed"
    detector : None -> planner v1 (LiDAR only; detection inputs are zeros)
               ObstacleDetector -> planner v2 (LiDAR + camera detections)
    waypoints: optional [(x, y), ...] from the global planner; default = straight 60 m route.
    """

    def __init__(self, scenario="static", detector=None, waypoints=None,
                 teleport_to_start=False, seed=None):
        super().__init__()
        self.client = airsim.CarClient()
        self.client.confirmConnection()
        self.scenario, self.detector = scenario, detector
        self.fixed_wps, self.teleport = waypoints, teleport_to_start
        self.rng = np.random.default_rng(seed)
        self.static, self.dynamic = [], []
        self.action_space = spaces.Box(np.array([-1.0, 0.0], np.float32), np.array([1.0, 1.0], np.float32))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)

    # ---------------- sensing
    def _state(self):
        k = self.client.getCarState().kinematics_estimated
        yaw = airsim.to_eularian_angles(k.orientation)[2]
        speed = math.hypot(k.linear_velocity.x_val, k.linear_velocity.y_val)
        return np.array([k.position.x_val, k.position.y_val]), yaw, speed, k.position.z_val

    def _lidar(self):
        """36 beams (10 deg each): nearest obstacle distance per sector."""
        beams = np.full(N_BEAMS, LIDAR_RANGE, np.float32)
        d = self.client.getLidarData(lidar_name=LIDAR_NAME)
        if len(d.point_cloud) < 3:
            return beams
        p = np.array(d.point_cloud, np.float32).reshape(-1, 3)
        p = p[p[:, 2] < GROUND_Z]
        if len(p) == 0:
            return beams
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        idx = ((az + 180.0) // (360.0 / N_BEAMS)).astype(int) % N_BEAMS
        np.minimum.at(beams, idx, np.minimum(np.hypot(p[:, 0], p[:, 1]), LIDAR_RANGE))
        return beams

    def _detections(self):
        """Camera frame -> detector -> 20-d feature vector (boxes, classes, confidence, motion)."""
        f = np.zeros(DET_FEATS, np.float32)
        r = self.client.simGetImages([airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)])[0]
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3).copy()
        dets = self.detector(img)
        if not dets:
            self.prev_det = None
            return f
        dets = sorted(dets, key=lambda d: -(d[2] - d[0]) * (d[3] - d[1]))[:N_DET]
        h, w = img.shape[:2]
        for i, (x1, y1, x2, y2, cf, k) in enumerate(dets):
            f[i * 6:(i + 1) * 6] = [k / self.detector.n_cls, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                                    (x2 - x1) / w, (y2 - y1) / h, cf]
        cx, area = f[1], f[3] * f[4]
        if self.prev_det is not None:                       # motion cue -> static vs dynamic
            f[-2] = np.clip((cx - self.prev_det[0]) * 10, -1, 1)
            f[-1] = np.clip((area - self.prev_det[1]) * 10, -1, 1)
        self.prev_det = (cx, area)
        return f

    def _obs(self, xy, yaw, speed, lidar):
        tgt = self.pts[self.k]
        bearing = math.atan2(tgt[1] - xy[1], tgt[0] - xy[0])
        nav = np.array([_wrap(bearing - yaw) / math.pi,
                        min(np.linalg.norm(tgt - xy) / 20.0, 1.0),
                        min(speed / 10.0, 1.0)], np.float32)
        det = self._detections() if self.detector is not None else np.zeros(DET_FEATS, np.float32)
        return np.concatenate([lidar / LIDAR_RANGE, nav, det]).astype(np.float32)

    # ---------------- obstacles
    def _spawn(self, xy, z):
        name = f"obs_{uuid.uuid4().hex[:8]}"
        pose = airsim.Pose(airsim.Vector3r(float(xy[0]), float(xy[1]), float(z)), airsim.to_quaternion(0, 0, 0))
        return self.client.simSpawnObject(name, "Cube", pose, airsim.Vector3r(1.5, 1.5, 1.5), False)

    def _point_on_path(self, s):
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        s = float(np.clip(s, 0, cum[-1]))
        i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
        a, b = self.pts[i], self.pts[i + 1]
        d = (b - a) / max(seg[i], 1e-6)
        return a + (s - cum[i]) * d, d, cum[-1]

    def _spawn_obstacles(self, n_static, n_dynamic, z):
        _, _, L = self._point_on_path(0)
        reps = max(1, int(L // PATH_LEN))
        for _ in range(n_static * reps):                    # static: on/near the route
            p, d, _ = self._point_on_path(self.rng.uniform(12, max(13, L - 8)))
            n = np.array([-d[1], d[0]])
            self.static.append(self._spawn(p + n * self.rng.uniform(-1.5, 1.5), z))
        for _ in range(n_dynamic * reps):                   # dynamic: cross the route
            p, d, _ = self._point_on_path(self.rng.uniform(15, max(16, L - 10)))
            n, side = np.array([-d[1], d[0]]), self.rng.choice([-1.0, 1.0])
            start = p + n * side * 8.0
            vel = -n * side * self.rng.uniform(1.5, 4.5)
            self.dynamic.append(dict(name=self._spawn(start, z), pos=start, vel=vel, trav=0.0))

    def _move_dynamic(self):
        for o in self.dynamic:
            o["pos"] = o["pos"] + o["vel"] * STEP_DT
            o["trav"] += np.linalg.norm(o["vel"]) * STEP_DT
            if o["trav"] > 16.0:                            # patrol back and forth
                o["vel"], o["trav"] = -o["vel"], 0.0
            pose = airsim.Pose(airsim.Vector3r(float(o["pos"][0]), float(o["pos"][1]), float(self.z0)),
                               airsim.to_quaternion(0, 0, 0))
            self.client.simSetObjectPose(o["name"], pose, True)

    def _clear_obstacles(self):
        for n in self.static + [o["name"] for o in self.dynamic]:
            try:
                self.client.simDestroyObject(n)
            except Exception:
                pass
        self.static, self.dynamic = [], []

    def _cross_track(self, xy):
        a, b = self.pts[self.k - 1], self.pts[self.k]
        ab = b - a
        t = np.clip(np.dot(xy - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        return float(np.linalg.norm(xy - (a + t * ab)))

    # ---------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.client
        self._clear_obstacles()
        c.simPause(False)
        c.reset()
        c.enableApiControl(True)
        time.sleep(0.3)
        xy, yaw, _, self.z0 = self._state()

        if self.fixed_wps is not None:                      # route from the global planner
            w = np.asarray(self.fixed_wps, float)
            if self.teleport:
                hd = math.atan2(w[1][1] - w[0][1], w[1][0] - w[0][0])
                c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(float(w[0][0]), float(w[0][1]), float(self.z0)),
                                                airsim.to_quaternion(0, 0, hd)), True)
                time.sleep(0.3)
                xy, yaw, _, self.z0 = self._state()
                w = w[1:]
            self.pts = np.vstack([xy, w])
        else:                                               # straight training route
            d = np.array([math.cos(yaw), math.sin(yaw)])
            self.pts = np.array([xy + d * WP_SPACING * i for i in range(int(PATH_LEN // WP_SPACING) + 1)])
        self.k = 1

        r = self.rng
        if self.scenario == "static":
            self._spawn_obstacles(int(r.integers(2, 6)), 0, self.z0)
        elif self.scenario == "dynamic":
            self._spawn_obstacles(0, int(r.integers(2, 5)), self.z0)
        else:
            self._spawn_obstacles(int(r.integers(0, 4)), int(r.integers(1, 4)), self.z0)

        self.prev_det, self.steps = None, 0
        c.simPause(True)
        xy, yaw, speed, _ = self._state()
        self.prev_dist = float(np.linalg.norm(self.pts[self.k] - xy))
        return self._obs(xy, yaw, speed, self._lidar()), {}

    def step(self, action):
        c = self.client
        ctrl = airsim.CarControls()
        ctrl.steering = float(np.clip(action[0], -1, 1))
        ctrl.throttle = float(np.clip(action[1], 0, 1)) * MAX_THROTTLE
        c.setCarControls(ctrl)
        self._move_dynamic()
        c.simContinueForTime(STEP_DT)
        self.steps += 1

        xy, yaw, speed, _ = self._state()
        lidar = self._lidar()
        collided = c.simGetCollisionInfo().has_collided
        dist = float(np.linalg.norm(self.pts[self.k] - xy))

        # ---------- reward (Table 3) ----------
        reward, terminated, success = 0.0, False, False
        if collided:
            reward, terminated = R_COLLISION, True                       # collision: -100, episode ends
        else:
            if lidar.min() < PROX_THRESH:
                reward += R_PROXIMITY                                    # obstacle proximity
            reward += R_LANE_KEEP if self._cross_track(xy) <= LANE_HALF_W else R_LANE_DEV
            reward += R_PROGRESS * (self.prev_dist - dist)               # +1 per metre toward waypoint
            if self.dynamic and min(np.linalg.norm(o["pos"] - xy) for o in self.dynamic) < NEAR_MISS_D:
                reward += R_NEAR_MISS                                    # dynamic near-miss
            if dist < WP_TOL:
                if self.k == len(self.pts) - 1:
                    reward, terminated, success = reward + R_GOAL, True, True   # goal reached
                else:
                    self.k += 1
                    dist = float(np.linalg.norm(self.pts[self.k] - xy))
        self.prev_dist = dist

        truncated = (not terminated) and self.steps >= MAX_STEPS
        info = dict(success=success, collision=bool(collided), timeout=truncated)
        return self._obs(xy, yaw, speed, lidar), float(reward), terminated, truncated, info

    def close(self):
        try:
            self._clear_obstacles()
            self.client.simPause(False)
            self.client.enableApiControl(False)
        except Exception:
            pass
