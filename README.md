# Subway Surfers RL Agent

A PyTorch Deep Q-Network (DQN) reinforcement learning agent that learns to play **Subway Surfers** directly from raw game screen pixels using OpenCV screen capture, a convolutional neural network, experience replay, target network synchronization, and resumable training checkpoints.

## Key Features

- **Pixel-Based Deep Q-Learning**: Trains an online CNN Q-network alongside a periodically synced target network (`SYNC_TARGET_FRAMES = 500`) using MSE Bellman loss and Adam optimization.
- **Experience Replay Buffer**: Stores `(state, action, reward, done, new_state)` transitions in a fixed-capacity deque (`20,000` frames) and samples random mini-batches (`batch_size = 32`) once warm-up (`500` frames) completes.
- **Linear Epsilon-Greedy Exploration**: Decays exploration probability linearly from `1.0` down to `0.02` over `150,000` frames.
- **Atomic Checkpointing**: Saves model weights, optimizer state, frame index, and current epsilon every `5,000` frames using a temporary file swap (`os.replace`) so training can be safely interrupted and resumed.
- **Game Environment Diagnostics**: Includes `test_train.py` to verify game-over detection, episode resets, and captured RGB frames (`death_frame.png`, `after_reset_frame.png`).

## Training Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `GAMMA` | `0.99` | Discount factor for future rewards |
| `LEARNING_RATE` | `1e-4` | Adam optimizer learning rate |
| `BATCH_SIZE` | `32` | Mini-batch size sampled per training step |
| `REPLAY_SIZE` | `20,000` | Maximum transitions in replay buffer |
| `REPLAY_START_SIZE` | `500` | Minimum transitions before gradient updates begin |
| `SYNC_TARGET_FRAMES` | `500` | Steps between target network weight syncs |
| `EPSILON_START` → `EPSILON_FINAL` | `1.0` → `0.02` | Linear exploration decay over `150,000` frames |
| `CHECKPOINT_EVERY` | `5,000` | Frames between saved `.pth` checkpoints |

## Project Structure

```text
subway-surfers-rl/
├── train.py          # DQN training loop, ExperienceBuffer, epsilon decay & checkpointing
├── test_train.py     # Environment sanity check (idle steps, game-over detection & reset frames)
├── play.py           # Inference / evaluation runner (placeholder)
├── requirements.txt  # Python dependencies
└── lib/              # Local environment & model modules (SubwaySurfersEnv, DQN — keep in repo)
```

> **Note**: `train.py` and `test_train.py` import `SubwaySurfersEnv` from `lib.environment` and `DQN` from `lib.dqn_model`. Make sure the `lib/` directory is pushed to GitHub and replace any hardcoded Windows paths (such as `C:\Users\krish\subway-surfers-rl`) with relative paths before running on another machine.

## Local Setup & Usage

Because this agent interacts directly with a live Subway Surfers game window / emulator via OpenCV screen capture and simulated controls (ADB / keyboard), it is designed to run **locally** (preferably with a CUDA-capable GPU) rather than on a headless cloud server like Railway.

### 1. Install Dependencies

```bash
pip install torch numpy opencv-python
```

*(Add any additional screen-capture or input libraries used by `lib/environment.py`, such as `mss`, `pyautogui`, or `adb`, to `requirements.txt`.)*

### 2. Verify the Game Environment

Launch Subway Surfers on your screen/emulator and run the environment check:

```bash
python test_train.py
```

This steps through the game until a game-over is detected and saves `death_frame.png` and `after_reset_frame.png` so you can verify frame capture and reset detection.

### 3. Train the DQN Agent

```bash
python train.py
```

- Automatically uses CUDA if available (`cuda`), falling back to `cpu`.
- Automatically resumes from `results/models/checkpoint.pth` if a checkpoint already exists.

## Author

**Manchala Krishna Harshith** — B.Tech. Artificial Intelligence & Data Analytics, IIT Madras  
[GitHub](https://github.com/krishnaharshith867) · [LinkedIn](https://linkedin.com/in/krishna-harshith-manchala)
