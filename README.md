# GridWorld: Q-learning vs SARSA

A from-scratch comparison of the two classic tabular reinforcement-learning methods, Q-learning
(off-policy) and SARSA (on-policy), on a small GridWorld written with NumPy. The script compares
their learning curves and prints the greedy policy each one learns. Final project for Principles
of AI (ARI500, Bahçeşehir University).

## The environment

A 6×6 grid. The agent starts top-left and must reach the goal bottom-right.

```
A . . . . .      A  start (0,0)        reward per step   -1
. # . . X .      G  goal  (5,5)        reaching G       +10, episode ends
. . . # . .      #  wall (blocks moves) stepping on X    -5, episode ends
. . . # . .      X  trap
. # . . X .
. . . . . G
```

In the policy maps below, walls are shown as `■`.

## Learned policies

```
Q-learning          SARSA
↓ → ↓ → → ↑         ↓ → ↓ ↓ → ↓
↓ ■ ↓ ← X ↓         ↓ ■ ↓ ← X ↓
→ → ↓ ■ ↓ ↓         → ↓ ↓ ■ → ↓
→ → ↓ ■ → ↓         → → ↓ ■ → ↓
↓ ■ ↓ ↓ X ↓         ↓ ■ ↓ ↓ X ↓
→ → → → → G         → → → → → G
```

From the start, both agents go down to the third row, cut across to the middle column,
drop to the bottom row and run right to the goal. That route threads between the walls and
never touches either trap. The two policies differ only in a few cells off that route.

## Training

Both agents use the same settings: 300 episodes, learning rate α = 0.1, discount γ = 0.95,
ε-greedy exploration with ε = 0.2, seed 42.

## Run it

```bash
pip install -r requirements.txt
python gridworld_q_learning_sarsa.py
```

It prints the grid, plots total reward per episode for both agents, and prints both policies.

## License

[MIT License](LICENSE).
