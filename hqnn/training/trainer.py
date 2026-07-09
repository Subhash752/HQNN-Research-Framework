import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from hqnn.models.classical import ClassicalMLP
from hqnn.models.hqnn import HQNN
def train_dqn(model_class, seed, episodes=200):

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = model_class(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    memory = deque(maxlen=5000)

    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    batch_size = 64

    rewards_history = []

    # ---- Exploration Counters ----
    random_actions = 0
    greedy_actions = 0

    for episode in range(episodes):

        state, _ = env.reset(seed=seed)
        state = torch.FloatTensor(state).unsqueeze(0)

        total_reward = 0
        done = False

        while not done:

            if random.random() < epsilon:
                action = env.action_space.sample()
                random_actions += 1   # exploration
            else:
                with torch.no_grad():
                    q_values = model(state)
                    action = torch.argmax(q_values).item()
                greedy_actions += 1   # exploitation

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)

            memory.append((state, action, reward, next_state_tensor, done))
            state = next_state_tensor
            total_reward += reward

            if len(memory) >= batch_size:

                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.cat(states)
                next_states = torch.cat(next_states)
                actions = torch.LongTensor(actions)
                rewards = torch.FloatTensor(rewards)
                dones = torch.FloatTensor(dones)

                q_values = model(states)
                next_q_values = model(next_states).detach()

                target = rewards + gamma * torch.max(next_q_values, dim=1)[0] * (1 - dones)

                loss = nn.MSELoss()(q_values.gather(1, actions.unsqueeze(1)).squeeze(), target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_reward)

    env.close()

    total_actions = random_actions + greedy_actions

    exploration_percent = (random_actions / total_actions) * 100
    exploitation_percent = (greedy_actions / total_actions) * 100

    print(f"\nSeed {seed} Results:")
    print(f"Exploration: {exploration_percent:.2f}%")
    print(f"Exploitation: {exploitation_percent:.2f}%")

    return rewards_history, exploration_percent, exploitation_percent