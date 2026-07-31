# Q-Learning Frozen Lake Game Solver

A complete, modular Python project implementing a Q-Learning reinforcement learning agent to solve the **Frozen Lake** game using the modern **Gymnasium** API.

This project covers the full machine learning workflow: agent definition, training, saving/loading models, visualization/plotting training metrics, and interactive/visual testing of the trained agent.

---

## Table of Contents
1. [Theoretical Background](#theoretical-background)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Usage Instructions](#usage-instructions)
5. [Key Hyperparameters](#key-hyperparameters)

---

## Theoretical Background

### The Frozen Lake Environment
Frozen Lake is a gridworld environment where the agent starts at a Start state `S` and must reach a Goal state `G` by traversing frozen cells `F` while avoiding holes `H`.
* **States**: The state is represented as a single integer (0 to 15 for a 4x4 grid, or 0 to 63 for an 8x8 grid), representing the grid coordinate: $State = row \times GridWidth + col$.
* **Actions**: The agent can take 4 discrete actions:
  * `0`: Move Left ($\leftarrow$)
  * `1`: Move Down ($\downarrow$)
  * `2`: Move Right ($\rightarrow$)
  * `3`: Move Up ($\uparrow$)
* **Rewards**: Reaching the goal `G` awards $+1.0$. Falling into a hole `H` or stepping on ice `F` awards $0.0$.
* **Slipperiness**:
  * **Deterministic (`is_slippery=False`)**: The agent moves exactly in the chosen direction.
  * **Stochastic (`is_slippery=True`)**: The surface is slippery, meaning the agent only has a $1/3$ chance of moving in the chosen direction and a $2/3$ chance of slipping to one of the two orthogonal directions.

### Q-Learning Algorithm
Q-Learning is a model-free, off-policy Temporal Difference (TD) reinforcement learning algorithm used to find the optimal action-selection policy.

The core update rule (based on the Bellman equation) is:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

Where:
* $Q(s, a)$: Current expected return of taking action $a$ in state $s$.
* $\alpha$ (alpha): Learning rate ($0 < \alpha \le 1$), controlling how much new information overrides old information.
* $r$: Immediate reward received.
* $\gamma$ (gamma): Discount factor ($0 \le \gamma < 1$), determining the importance of future rewards.
* $\max_{a'} Q(s', a')$: Estimate of the optimal future value from the next state $s'$.

### Exploration vs. Exploitation
To balance learning new paths and using known good paths, we use an **$\epsilon$-greedy policy**:
* With probability $\epsilon$ (epsilon), the agent chooses a random action (**exploration**).
* With probability $1 - \epsilon$, the agent chooses the action with the maximum Q-value for the current state (**exploitation**).
* Over time, $\epsilon$ decays exponentially to ensure the agent eventually exploits its learned knowledge.

---

## Project Structure

* **[requirements.txt](file:///c:/Users/sknaz/OneDrive/Desktop/game/requirements.txt)**: Specifies project dependencies (`gymnasium`, `numpy`, `pandas`, `matplotlib`, and `pygame`).
* **[agent.py](file:///c:/Users/sknaz/OneDrive/Desktop/game/agent.py)**: Contains the `QLearningAgent` class, encapsulating the Q-table, $\epsilon$-greedy action selection, Q-table TD updates, decay functions, and save/load utilities.
* **[train.py](file:///c:/Users/sknaz/OneDrive/Desktop/game/train.py)**: Contains the training loop which executes episodes, coordinates state transitions with the agent, tracks reward/steps history, and prints progress statistics.
* **[plot.py](file:///c:/Users/sknaz/OneDrive/Desktop/game/plot.py)**: Reads the saved training metrics and uses Pandas/Matplotlib to plot rolling success rates and step counts.
* **[test.py](file:///c:/Users/sknaz/OneDrive/Desktop/game/test.py)**: Loads a saved Q-table, instantiates the environment in visual (`human` mode) or console mode, and tracks evaluation success rates.
* **[main.py](file:///c:/Users/sknaz/OneDrive/Desktop/game/main.py)**: The central orchestrator CLI. It dynamically adjusts training hyperparameters depending on whether the environment is slippery or deterministic, then runs training, plotting, and evaluation.

---

## Installation

1. Clone or download this project to your local directory.
2. Open a terminal/command prompt in the project folder.
3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Instructions

### 1. Web Application (Streamlit)
You can run the interactive Streamlit web interface to configure, train, plot, and test the agent directly in your browser:
```bash
streamlit run app.py
```
*This launches a local web server (usually at `http://localhost:8501`) containing a graphical panel to adjust environment properties and hyperparameters, trigger training with real-time logs, display plotting curves, and view the learned Q-table.*

---

### 2. Command-Line Interface (CLI)
Alternatively, the project uses `main.py` as a command-line interface with a required `--mode` argument.

### 1. Training the Agent
To train the agent in deterministic mode:
```bash
python main.py --mode train --map-size 4x4
```
To train the agent in slippery (stochastic) mode:
```bash
python main.py --mode train --map-size 4x4 --slippery
```
*This runs the training episodes and saves `q_table.csv` and `training_metrics.csv`.*

### 2. Plotting Performance
To generate the training plots from the saved metrics CSV:
```bash
python main.py --mode plot
```
*This reads `training_metrics.csv` and saves the rolling average charts as `learning_curves.png`.*

### 3. Testing / Evaluating the Agent
To test the trained agent's performance using the saved Q-table:
```bash
python main.py --mode test --map-size 4x4 --no-visual
```
*This loads `q_table.csv` and runs evaluation episodes, outputting the path and success status of each episode.*

### 4. Custom Parameter Runs
You can specify custom training parameters:
```bash
python main.py --mode train --episodes 5000 --lr 0.1 --gamma 0.95 --epsilon-decay 0.999 --q-table custom_q.csv --metrics custom_metrics.csv
```

### 5. Standalone Scripts
You can also run plotting or evaluation scripts independently on existing files:
* **Plotting**:
  ```bash
  python plot.py --metrics training_metrics.csv --output custom_plot.png
  ```
* **Testing / Visualizing**:
  ```bash
  python -c "import test; test.test_agent(map_size='4x4', is_slippery=False, q_table_path='q_table.csv')"
  ```

---

## Key Hyperparameters

| Parameter | Deterministic Default | Slippery Default | Description |
|---|---|---|---|
| **Learning Rate ($\alpha$)** | `0.1` | `0.1` | Step size for updating Q-values. |
| **Discount Factor ($\gamma$)** | `0.99` | `0.99` | Quantifies importance of future rewards. |
| **Episodes** | `2000` | `15000` | Total training iterations. |
| **Epsilon Decay** | `0.998` | `0.9998` | Decays exploration probability per episode. |
| **Min Epsilon** | `0.01` | `0.01` | Lower limit for exploration probability. |
