# Princples-of-AI
Final Project
GridWorld: Q-Learning vs SARSA

Project Goals
Implement a minimal but functional GridWorld without external dependencies.
Train agents using Q-Learning (off-policy) and SARSA (on-policy).
Track and compare learning curves, convergence speeds, and final policies.

Step 1 — Setup & Imports
Importing numpy and matplotlib for numerical operations and visualizations.
Configuring dark-themed plots for a cleaner Kaggle output.
Setting a random seed for reproducibility across runs.
Defining the environment grid size and available agent actions.

Step 2 — Building the GridWorld Environment
Here we define our custom GridWorld — a rectangular grid where an agent navigates from a start position to a goal, avoiding obstacles and traps along the way.

Step 3 — Implementing Q-Learning
In this step, we apply Q-Learning, an off-policy reinforcement learning algorithm, to train our agent in the GridWorld environment.

Step 4-Implementing SARSA
Here we apply SARSA, an on-policy reinforcement learning algorithm. Unlike Q-Learning, SARSA updates its Q-values based on the actual action the agent takes in the next state — not the optimal action in theory.

Step 5-Comparing Q-Learning and SARSA
Now that both agents have trained, it's time to visualize their performance and strategies.
