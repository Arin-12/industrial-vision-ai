import numpy as np
from pathlib import Path
from stable_baselines3 import PPO
from src.env.inspection_env import ActiveInspectionEnv

DATA_PATH = Path("experiments/metal_nut_patch_scores.npz")
data = np.load(DATA_PATH)
patch_scores = data["patch_scores"]  # (115, 4, 4)
labels = data["labels"]              # (115,)

# Stratified 70/30 split so RL agent is evaluated on unseen images
rng = np.random.default_rng(42)
indices = rng.permutation(len(labels))
split = int(0.7 * len(labels))
train_idx, test_idx = indices[:split], indices[split:]

train_scores, train_labels = patch_scores[train_idx], labels[train_idx]
test_scores, test_labels = patch_scores[test_idx], labels[test_idx]


def evaluate_policy(policy_fn, scores, y_true, max_steps=6, threshold=0.5):
    correct, detected_defects, total_defects, total_steps = 0, 0, 0, 0
    for i in range(len(y_true)):
        env = ActiveInspectionEnv(
            scores[i : i + 1], y_true[i : i + 1], grid_size=4, max_steps=max_steps
        )
        obs, _ = env.reset(seed=i)
        done = False
        while not done:
            action = policy_fn(obs, env)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated

        pred = 1 if env.current_max >= threshold else 0
        gt = int(y_true[i])
        correct += int(pred == gt)
        total_steps += info["steps"]
        if gt == 1:
            total_defects += 1
            detected_defects += int(pred == 1)

    acc = correct / len(y_true)
    recall = detected_defects / max(total_defects, 1)
    avg_steps = total_steps / len(y_true)
    return acc, recall, avg_steps


# Baseline 1: Random unvisited patch
def random_policy(obs, env):
    visited = obs[16:32]
    unvisited = np.where(visited == 0)[0]
    if len(unvisited) == 0 or env.steps_taken >= env.max_steps:
        return 16  # STOP
    return int(np.random.choice(unvisited))


# Baseline 2: Fixed raster scan (0, 1, 2, ...)
def fixed_scan_policy(obs, env):
    if env.steps_taken >= env.max_steps or env.steps_taken >= 16:
        return 16
    return env.steps_taken


print("Running ActiveVision Quality vs. Compute Benchmark on unseen test set...\n")
print(f"{'Budget':<8} | {'Policy':<12} | {'Accuracy':<10} | {'Recall':<10} | {'Avg Steps':<10}")
print("-" * 60)

for budget in [2, 4, 6, 8, 12]:
    # Evaluate baselines
    r_acc, r_rec, r_steps = evaluate_policy(random_policy, test_scores, test_labels, max_steps=budget)
    f_acc, f_rec, f_steps = evaluate_policy(fixed_scan_policy, test_scores, test_labels, max_steps=budget)

    # Train PPO agent on this compute budget
    train_env = ActiveInspectionEnv(train_scores, train_labels, grid_size=4, max_steps=budget)
    model = PPO("MlpPolicy", train_env, verbose=0, seed=42, learning_rate=3e-4)
    model.learn(total_timesteps=25_000)

    def ppo_policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    p_acc, p_rec, p_steps = evaluate_policy(ppo_policy, test_scores, test_labels, max_steps=budget)

    print(f"{budget:<8} | {'Random':<12} | {r_acc:<10.3f} | {r_rec:<10.3f} | {r_steps:<10.2f}")
    print(f"{budget:<8} | {'Fixed Scan':<12} | {f_acc:<10.3f} | {f_rec:<10.3f} | {f_steps:<10.2f}")
    print(f"{budget:<8} | {'PPO (RL)':<12} | {p_acc:<10.3f} | {p_rec:<10.3f} | {p_steps:<10.2f}")
    print("-" * 60)