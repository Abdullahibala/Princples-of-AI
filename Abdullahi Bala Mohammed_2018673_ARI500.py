# =========================================================
# STEP 1 — SETUP & IMPORTS
# =========================================================

import numpy as np
import matplotlib.pyplot as plt
import random

plt.style.use("dark_background")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

GRID_ROWS = 6
GRID_COLS = 6

ACTIONS = ['U', 'R', 'D', 'L']
ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}

print(f"Environment: {GRID_ROWS}x{GRID_COLS} | Actions: {ACTIONS}")


# =========================================================
# STEP 2 — GRIDWORLD ENVIRONMENT
# =========================================================

class GridWorld:
    def __init__(self, rows, cols, start, goal, obstacles=None, traps=None):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.obstacles = obstacles if obstacles else []
        self.traps = traps if traps else []
        self.reset()

    def reset(self):
        self.agent_pos = self.start
        return self.state()

    def state(self):
        return self.agent_pos

    def step(self, action):
        r, c = self.agent_pos

        if action == 'U': r -= 1
        elif action == 'D': r += 1
        elif action == 'L': c -= 1
        elif action == 'R': c += 1

        r = min(max(r, 0), self.rows - 1)
        c = min(max(c, 0), self.cols - 1)

        if (r, c) in self.obstacles:
            r, c = self.agent_pos

        self.agent_pos = (r, c)

        if self.agent_pos == self.goal:
            return self.state(), 10, True
        elif self.agent_pos in self.traps:
            return self.state(), -5, True
        else:
            return self.state(), -1, False

    def render(self):
        grid = [['.' for _ in range(self.cols)] for _ in range(self.rows)]
        for o in self.obstacles:
            grid[o[0]][o[1]] = '#'
        for t in self.traps:
            grid[t[0]][t[1]] = 'X'
        grid[self.goal[0]][self.goal[1]] = 'G'
        grid[self.agent_pos[0]][self.agent_pos[1]] = 'A'
        for row in grid:
            print(" ".join(row))
        print()


# =========================================================
# STEP 3 — ε-GREEDY POLICY
# =========================================================

def epsilon_greedy(Q, state_idx, epsilon):
    if random.random() < epsilon:
        return random.randint(0, len(ACTIONS) - 1)
    return np.argmax(Q[state_idx])


# =========================================================
# STEP 4 — Q-LEARNING (OFF-POLICY)
# =========================================================

def train_q_learning(env, episodes=300, alpha=0.1, gamma=0.95, epsilon=0.2):
    Q = np.zeros((env.rows * env.cols, len(ACTIONS)))
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        s_idx = state[0] * env.cols + state[1]
        total_reward = 0
        done = False

        while not done:
            a_idx = epsilon_greedy(Q, s_idx, epsilon)
            action = ACTIONS[a_idx]

            next_state, reward, done = env.step(action)
            ns_idx = next_state[0] * env.cols + next_state[1]

            Q[s_idx, a_idx] += alpha * (
                reward + gamma * np.max(Q[ns_idx]) - Q[s_idx, a_idx]
            )

            s_idx = ns_idx
            total_reward += reward

        rewards.append(total_reward)

    return Q, rewards


# =========================================================
# STEP 5 — SARSA (ON-POLICY)
# =========================================================

def train_sarsa(env, episodes=300, alpha=0.1, gamma=0.95, epsilon=0.2):
    Q = np.zeros((env.rows * env.cols, len(ACTIONS)))
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        s_idx = state[0] * env.cols + state[1]
        a_idx = epsilon_greedy(Q, s_idx, epsilon)
        total_reward = 0
        done = False

        while not done:
            action = ACTIONS[a_idx]
            next_state, reward, done = env.step(action)
            ns_idx = next_state[0] * env.cols + next_state[1]
            next_a_idx = epsilon_greedy(Q, ns_idx, epsilon)

            Q[s_idx, a_idx] += alpha * (
                reward + gamma * Q[ns_idx, next_a_idx] - Q[s_idx, a_idx]
            )

            s_idx = ns_idx
            a_idx = next_a_idx
            total_reward += reward

        rewards.append(total_reward)

    return Q, rewards


# =========================================================
# STEP 6 — CREATE ENVIRONMENT
# =========================================================

env = GridWorld(
    rows=GRID_ROWS,
    cols=GRID_COLS,
    start=(0, 0),
    goal=(5, 5),
    obstacles=[(1, 1), (2, 3), (3, 3), (4, 1)],
    traps=[(1, 4), (4, 4)]
)

env.render()


# =========================================================
# STEP 7 — TRAIN BOTH AGENTS
# =========================================================

Q_q, q_rewards = train_q_learning(env)
Q_sarsa, sarsa_rewards = train_sarsa(env)

print("Training finished ✔")


# =========================================================
# STEP 8 — LEARNING CURVE COMPARISON
# =========================================================

plt.figure(figsize=(10, 5))
plt.plot(q_rewards, label="Q-Learning")
plt.plot(sarsa_rewards, label="SARSA")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning vs SARSA")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# =========================================================
# STEP 9 — POLICY VISUALIZATION
# =========================================================

def plot_policy(Q, env, title):
    arrows = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    grid = np.full((env.rows, env.cols), " ")

    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.obstacles:
                grid[r, c] = "■"
            elif (r, c) in env.traps:
                grid[r, c] = "X"
            elif (r, c) == env.goal:
                grid[r, c] = "G"
            else:
                idx = r * env.cols + c
                grid[r, c] = arrows[np.argmax(Q[idx])]

    print(f"\n{title} Policy:")
    for row in grid:
        print(" ".join(row))


plot_policy(Q_q, env, "Q-Learning")
plot_policy(Q_sarsa, env, "SARSA")
