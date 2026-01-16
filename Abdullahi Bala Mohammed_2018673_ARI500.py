# Step 1 — Setup & Imports


import numpy as np
import matplotlib.pyplot as plt
import random

# Optional: make plots dark-themed by default for Kaggle
plt.style.use('dark_background')

# For reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Environment size
GRID_ROWS = 6
GRID_COLS = 6

# Actions (Up, Right, Down, Left)
ACTIONS = ['U', 'R', 'D', 'L']
ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}

print(f"Environment: {GRID_ROWS}x{GRID_COLS} | Actions: {ACTIONS}")
# Step 2 — Define GridWorld Environment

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
        """Reset the agent to the start position."""
        self.agent_pos = self.start
        return self.state()
    
    def state(self):
        """Return current state as (row, col) tuple."""
        return self.agent_pos
    
    def step(self, action):
        """Take an action and return new_state, reward, done."""
        r, c = self.agent_pos
        if action == 'U': r -= 1
        elif action == 'D': r += 1
        elif action == 'L': c -= 1
        elif action == 'R': c += 1
        
        # Stay inside bounds
        if r < 0: r = 0
        if r >= self.rows: r = self.rows - 1
        if c < 0: c = 0
        if c >= self.cols: c = self.cols - 1
        
        # If next cell is obstacle → stay put
        if (r, c) in self.obstacles:
            r, c = self.agent_pos
        
        self.agent_pos = (r, c)
        
        # Determine reward and done
        if self.agent_pos == self.goal:
            return self.state(), 10, True  # Goal reward
        elif self.agent_pos in self.traps:
            return self.state(), -5, True  # Trap penalty
        else:
            return self.state(), -1, False  # Step cost
    
    def render(self):
        """Print the current grid with agent position."""
        grid = [['.' for _ in range(self.cols)] for _ in range(self.rows)]
        for (ro, co) in self.obstacles:
            grid[ro][co] = '#'
        for (rt, ct) in self.traps:
            grid[rt][ct] = 'X'
        gr, gc = self.goal
        grid[gr][gc] = 'G'
        ar, ac = self.agent_pos
        grid[ar][ac] = 'A'
        
        for row in grid:
            print(' '.join(row))
        print()
        # Create a 6x6 GridWorld example
env = GridWorld(
    rows=GRID_ROWS,
    cols=GRID_COLS,
    start=(0, 0),
    goal=(5, 5),
    obstacles=[(1, 1), (2, 3), (3, 3), (4, 1)],
    traps=[(1, 4), (4, 4)]
)

state = env.reset()
env.render()
# Step 4 — SARSA Implementation


def train_sarsa(env, episodes=500, alpha=0.1, gamma=0.99, epsilon=0.1):
    # Initialize Q-table
    Q = np.zeros((env.rows * env.cols, len(ACTIONS)))
    episode_rewards = []

    for ep in range(episodes):
        state = env.reset()
        s_idx = state[0] * env.cols + state[1]
        action_idx = epsilon_greedy(Q, s_idx, epsilon)
        total_reward = 0
        done = False

        while not done:
            action = ACTIONS[action_idx]
            new_state, reward, done = env.step(action)
            ns_idx = new_state[0] * env.cols + new_state[1]

            # Choose next action ON-POLICY
            next_action_idx = epsilon_greedy(Q, ns_idx, epsilon)

            # SARSA update
            Q[s_idx, action_idx] += alpha * (reward + gamma * Q[ns_idx, next_action_idx] - Q[s_idx, action_idx])

            s_idx = ns_idx
            action_idx = next_action_idx
            total_reward += reward

        episode_rewards.append(total_reward)

    return Q, episode_rewards

# --- Train SARSA agent ---
Q_sarsa, sarsa_rewards = train_sarsa(env, episodes=300, alpha=0.1, gamma=0.95, epsilon=0.2)
print("Training complete! Final Q-table shape:", Q_sarsa.shape)
# Step 5 — Compare Q-Learning & SARSA
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Learning Curves ---
plt.figure(figsize=(10, 5))
plt.plot(q_rewards, label="Q-Learning", color="#58a6ff", alpha=0.8)
plt.plot(sarsa_rewards, label="SARSA", color="#f78166", alpha=0.8)
plt.xlabel("Episode", color="#c9d1d9")
plt.ylabel("Total Reward", color="#c9d1d9")
plt.title("Learning Curves: Q-Learning vs SARSA", color="#c9d1d9")
plt.legend()
plt.grid(alpha=0.3, color="#30363d")
plt.gca().set_facecolor("#0d1117")
plt.gcf().patch.set_facecolor("#0d1117")
plt.show()

# --- 2. Policy Visualization ---
def plot_policy(Q, env, title):
    policy_grid = np.full((env.rows, env.cols), " ")
    arrows = {0:"↑", 1:"→", 2:"↓", 3:"←"}
    
    for r in range(env.rows):
        for c in range(env.cols):
            if (r,c) in env.obstacles:
                policy_grid[r,c] = "■"  # Obstacle
                continue
            if (r,c) in env.traps:
                policy_grid[r,c] = "X"  # Trap
                continue
            if (r,c) == env.goal:
                policy_grid[r,c] = "G"  # Goal
                continue
            state_idx = r*env.cols+c
            best_action = np.argmax(Q[state_idx])
            policy_grid[r,c] = arrows[best_action]
    
    print(f"\n{title} Policy:")
    for row in policy_grid:
        print(" ".join(row))

plot_policy(Q_table, env, "Q-Learning")  
plot_policy(Q_sarsa, env, "SARSA")