import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ActiveInspectionEnv(gym.Env):
    """
    Budget-aware sequential visual inspection simulator.
    Divides a product image into (grid_size x grid_size) high-res patches.
    Agent selects which patch to inspect next or chooses STOP.
    """

    def __init__(
        self,
        patch_scores: np.ndarray,   # Precomputed (N, grid_size, grid_size) PatchCore/DINOv2 anomaly maps
        labels: np.ndarray,         # Ground-truth image labels (0=good, 1=defective)
        grid_size: int = 4,
        max_steps: int = 6,
        alpha: float = 1.0,         # Quality improvement weight
        beta: float = 0.02,         # Per-patch compute cost penalty
        miss_penalty: float = 3.0,  # Penalty for missing a defect at STOP
    ):
        super().__init__()
        self.patch_scores = patch_scores
        self.labels = labels
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.max_steps = max_steps
        self.alpha = alpha
        self.beta = beta
        self.miss_penalty = miss_penalty

        # Actions: 0..(num_patches-1) = inspect patch; num_patches = STOP
        self.action_space = spaces.Discrete(self.num_patches + 1)

        # State: [observed_scores (16), visited_mask (16), remaining_budget_ratio (1)]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_patches * 2 + 1,), dtype=np.float32
        )

        self.idx = 0
        self.visited = None
        self.observed = None
        self.steps_taken = 0
        self.current_max = 0.0

    def _get_obs(self) -> np.ndarray:
        budget_ratio = np.array(
            [(self.max_steps - self.steps_taken) / self.max_steps], dtype=np.float32
        )
        return np.concatenate([self.observed, self.visited, budget_ratio]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = self.np_random.integers(0, len(self.patch_scores))
        self.visited = np.zeros(self.num_patches, dtype=np.float32)
        self.observed = np.zeros(self.num_patches, dtype=np.float32)
        self.steps_taken = 0
        self.current_max = 0.0
        return self._get_obs(), {}

    def step(self, action: int):
        stop_action = self.num_patches
        terminated = False
        reward = 0.0

        if action == stop_action or self.steps_taken >= self.max_steps:
            terminated = True
            pred_defect = 1 if self.current_max >= 0.5 else 0
            gt_defect = int(self.labels[self.idx])
            if pred_defect == gt_defect:
                reward += 1.0
            elif gt_defect == 1 and pred_defect == 0:
                reward -= self.miss_penalty  # Missed defect penalty
            else:
                reward -= 0.5  # False positive penalty
        else:
            self.steps_taken += 1
            score_map = self.patch_scores[self.idx].flatten()
            if self.visited[action] == 1.0:
                reward -= self.beta * 1.5  # Extra penalty for re-visiting same patch
            else:
                self.visited[action] = 1.0
                self.observed[action] = float(score_map[action])
                new_max = max(self.current_max, self.observed[action])
                delta_q = new_max - self.current_max
                self.current_max = new_max
                reward += self.alpha * delta_q - self.beta

        return self._get_obs(), float(reward), terminated, False, {"steps": self.steps_taken}