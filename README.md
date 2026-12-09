# RCMR Robot Learning

[![CI](https://github.com/<github-user>/rcmr-robot-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/<github-user>/rcmr-robot-learning/actions/workflows/ci.yml)
![ROS 2](https://img.shields.io/badge/ROS%202-Gazebo-22314E?logo=ros)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reinforcement learning for mobile robot navigation on the **Resource-Constrained Mobile Robot
(RCMR) platform**: a lidar-based Deep Q-Network that learns collision-free goal reaching in
ROS 2 Gazebo, and an offline RL pipeline that learns navigation policies from logged
transitions without further interaction.

The robot hardware stack (SLAM, navigation, TensorRT perception, Neural-ODE adaptive control)
lives in the companion repository
[`rcmr-adaptive-autonomy-stack`](https://github.com/<github-user>/rcmr-adaptive-autonomy-stack).

## Pipeline

```mermaid
flowchart LR
    subgraph Gazebo simulation
        GZ[dqn_gazebo<br/>stages 1-4, goal spawning]
        ENV[dqn_environment<br/>24-beam lidar + goal distance and angle]
        AG[dqn_agent<br/>DQN, 5 discrete actions]
    end
    GZ --> ENV
    ENV -->|state, reward| AG
    AG -->|action| ENV
    ENV -->|/cmd_vel| ROBOT[Mobile robot<br/>simulated or real]
    subgraph Offline RL
        BEH[epsilon-greedy BFS expert] --> DATA[Logged transitions<br/>.npz / .csv]
        DATA --> BUF[OfflineDataset replay buffer]
        BUF --> POL[Policy network]
    end
```

## Repository layout

| Folder | Method | Contents |
|---|---|---|
| [`01_turtlebot3_dqn_ros2`](01_turtlebot3_dqn_ros2) | Deep Q-Network | ROS 2 nodes for the Gazebo world (`dqn_gazebo`), the RL environment (`dqn_environment`), the agent (`dqn_agent`), testing (`dqn_test`) and live graphs (`action_graph`, `result_graph`), plus a trained model |
| [`02_offline_grid_rl`](02_offline_grid_rl) | Offline RL | Obstacle grid-navigation environment, dataset collection with an epsilon-greedy shortest-path expert, offline replay buffer, MLP networks, and ready-made CSV datasets |

### DQN navigation details

| Item | Value |
|---|---|
| State (26) | 24 lidar ranges, distance to goal, heading error to goal |
| Actions (5) | 0.2 m/s forward with angular velocity 1.5, 0.75, 0, -0.75 or -1.5 rad/s |
| Reward | Heading alignment term plus a distance-weighted obstacle penalty; +100 on reaching the goal, -50 on collision |
| Training | 500k-transition replay memory, target network synced every 5000 steps, epsilon decaying from 1.0 to 0.05 |
| Curriculum | Gazebo stages 1 to 4 with increasing obstacle complexity |

### Offline RL details

| Item | Value |
|---|---|
| Observation | Normalised robot position and goal position |
| Actions | 4 cardinal moves |
| Reward | +1 at goal, -1 for hitting an obstacle, -0.01 per step |
| Data quality | Controlled by `--epsilon`: low gives expert data, high gives medium or mixed data |

## Getting started

### DQN navigation in Gazebo (ROS 2)

Requires ROS 2 with the TurtleBot3 simulation packages (`turtlebot3_gazebo`, `turtlebot3_msgs`)
and TensorFlow.

```bash
mkdir -p ~/rl_ws/src && ln -s "$PWD/01_turtlebot3_dqn_ros2" ~/rl_ws/src/
cd ~/rl_ws && colcon build --symlink-install && source install/setup.bash
export TURTLEBOT3_MODEL=burger

ros2 launch turtlebot3_gazebo turtlebot3_dqn_stage1.launch.py   # terminal 1
ros2 run turtlebot3_dqn dqn_gazebo 1                             # terminal 2
ros2 run turtlebot3_dqn dqn_environment                          # terminal 3
ros2 run turtlebot3_dqn dqn_agent                                # terminal 4
ros2 run turtlebot3_dqn result_graph                             # optional
```

### Offline RL

```bash
pip install torch numpy
cd 02_offline_grid_rl/offline_grid_rl
python data/collect_dataset.py --size 8 --episodes 2000 --epsilon 0.3 --out datasets/grid_mixed.npz
```

Ready-made datasets are in `02_offline_grid_rl/datasets` (`train.csv`, `eval_challenge.csv`,
`eval_solution.csv`, and three sample obstacle maps).

## Third-party code

| Folder | Source | License |
|---|---|---|
| `01_turtlebot3_dqn_ros2` | [ROBOTIS-GIT/turtlebot3_machine_learning](https://github.com/ROBOTIS-GIT/turtlebot3_machine_learning) | Apache-2.0 |

## Citation

Use the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

Original code is released under the [MIT License](LICENSE). Third-party folders keep their own licenses.
