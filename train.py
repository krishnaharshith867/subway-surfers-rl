import sys
import time
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(r'C:\Users\krish\subway-surfers-rl')
from lib.environment import SubwaySurfersEnv
from lib.dqn_model import DQN

# ── Hyperparameters ──────────────────────────────────────────
GAMMA = 0.99
BATCH_SIZE = 32
REPLAY_SIZE = 20000
REPLAY_START_SIZE = 500
LEARNING_RATE = 1e-4
SYNC_TARGET_FRAMES = 500
EPSILON_START = 1.0
EPSILON_FINAL = 0.02
EPSILON_DECAY_FRAMES = 150000
CHECKPOINT_EVERY = 5000
CHECKPOINT_PATH = r'C:\Users\krish\subway-surfers-rl\results\models\checkpoint.pth'

Experience = collections.namedtuple(
    'Experience', field_names=['state', 'action', 'reward', 'done', 'new_state']
)


class ExperienceBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def __len__(self):
        return len(self.buffer)

    def append(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, dones, next_states = zip(
            *[self.buffer[idx] for idx in indices]
        )
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.uint8),
            np.array(next_states),
        )


def select_action(state, net, epsilon, action_space_n, device):
    if np.random.random() < epsilon:
        action = np.random.randint(action_space_n)
    else:
        with torch.no_grad():
            state_v = torch.tensor(np.array([state]), dtype=torch.float32).to(device)
            q_vals = net(state_v)
            action = int(torch.argmax(q_vals, dim=1).item())
    return action


def calc_loss(batch, net, target_net, device):
    states, actions, rewards, dones, next_states = batch

    states_v = torch.tensor(states, dtype=torch.float32).to(device)
    next_states_v = torch.tensor(next_states, dtype=torch.float32).to(device)
    actions_v = torch.tensor(actions, dtype=torch.int64).to(device)
    rewards_v = torch.tensor(rewards, dtype=torch.float32).to(device)
    dones_v = torch.tensor(dones, dtype=torch.bool).to(device)

    state_action_values = net(states_v).gather(
        1, actions_v.unsqueeze(-1)
    ).squeeze(-1)

    with torch.no_grad():
        next_state_values = target_net(next_states_v).max(1)[0]
        next_state_values[dones_v] = 0.0
        next_state_values = next_state_values.detach()

    expected_state_action_values = rewards_v + GAMMA * next_state_values

    return nn.MSELoss()(state_action_values, expected_state_action_values)


def save_checkpoint(net, optimizer, frame_idx, epsilon):
    import os
    temp_path = CHECKPOINT_PATH + ".tmp"
    torch.save({
        'frame_idx': frame_idx,
        'epsilon': epsilon,
        'model_state_dict': net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, temp_path)
    os.replace(temp_path, CHECKPOINT_PATH)
    print(f"Checkpoint saved at frame {frame_idx}")


def load_checkpoint(net, optimizer):
    import os
    if not os.path.exists(CHECKPOINT_PATH):
        return 0, EPSILON_START

    checkpoint = torch.load(CHECKPOINT_PATH, weights_only=False)
    net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Resumed from frame {checkpoint['frame_idx']}")
    return checkpoint['frame_idx'], checkpoint['epsilon']


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    env = SubwaySurfersEnv()

    net = DQN(env.observation_shape, env.action_space_n).to(device)
    target_net = DQN(env.observation_shape, env.action_space_n).to(device)
    target_net.load_state_dict(net.state_dict())

    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    buffer = ExperienceBuffer(REPLAY_SIZE)

    frame_idx, epsilon = load_checkpoint(net, optimizer)

    state = env.reset()
    state = state.astype(np.float32) / 255.0

    episode_reward = 0.0
    episode_count = 0

    while True:
        frame_idx += 1

        epsilon = max(
            EPSILON_FINAL,
            EPSILON_START - frame_idx / EPSILON_DECAY_FRAMES
        )

        action = select_action(state, net, epsilon, env.action_space_n, device)
        new_state, reward, done, info = env.step(action)
        new_state = new_state.astype(np.float32) / 255.0

        if not info.get('warmup', False):
            episode_reward += reward
            exp = Experience(state, action, reward, done, new_state)
            buffer.append(exp)

        state = new_state

        if done:
            episode_count += 1
            print(f"Episode {episode_count} | frame {frame_idx} | "
                  f"reward {episode_reward:.2f} | epsilon {epsilon:.3f}")
            episode_reward = 0.0
            state = env.reset()
            state = state.astype(np.float32) / 255.0

        if len(buffer) < REPLAY_START_SIZE:
            continue

        batch = buffer.sample(BATCH_SIZE)
        optimizer.zero_grad()
        loss = calc_loss(batch, net, target_net, device)
        loss.backward()
        optimizer.step()

        if frame_idx % SYNC_TARGET_FRAMES == 0:
            target_net.load_state_dict(net.state_dict())
            print(f"Target network synced at frame {frame_idx}")

        if frame_idx % CHECKPOINT_EVERY == 0:
            save_checkpoint(net, optimizer, frame_idx, epsilon)


if __name__ == "__main__":
    main()