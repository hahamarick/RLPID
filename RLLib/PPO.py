import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import random

# 設定隨機種子以確保結果的可重複性
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

class SimpleEnv:
    def __init__(self):
        self.state = 0
        self.state_done = 0
    
    def reset(self):
        self.state = (random.randrange(21) - 10)
        self.state_done = 0
        return np.array([self.state])  # 返回一個 1D numpy 陣列
    
    def step(self, action):
        if random.randrange(10) < random.randrange(10):
            self.state += (random.randrange(11) - 5)
        if action == 0:
            self.state -= 1
        else:
            self.state += 1
        
        reward = 1 if self.state == 0 else -1
        if self.state >= 50 or self.state <= -50 or self.state == 0:
            self.state_done = 1
        return np.array([self.state]), reward, self.state_done, {}

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        
    def forward(self, state):
        action_probs = self.actor(state)
        state_value = self.critic(state)
        return action_probs, state_value

class PPO:
    def __init__(self, state_dim, action_dim, lr, gamma, eps_clip, K_epochs):
        self.lr = lr
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.policy_old = ActorCritic(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()
    
    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)  # 添加批次維度
            action_probs, _ = self.policy_old(state)
            dist = Categorical(action_probs)
            action = dist.sample()
        return action.item()
    
    def update(self, memory):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        
        rewards = torch.tensor(rewards, dtype=torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        
        old_states = torch.squeeze(torch.stack(memory.states).detach()).float()
        old_actions = torch.squeeze(torch.stack(memory.actions).detach()).float()
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs).detach()).float()
        if old_states.dim() == 1:
            old_states = old_states.unsqueeze(1)
        if old_actions.dim() == 1:
            old_actions = old_actions.unsqueeze(1)        
        if old_logprobs.dim() == 1:
            old_logprobs = old_logprobs.unsqueeze(1)        
        
        for _ in range(self.K_epochs):
            logprobs, state_values = self.policy(old_states)
            dist = Categorical(logprobs)
            new_logprobs = dist.log_prob(old_actions)
            
            ratios = torch.exp(new_logprobs - old_logprobs.detach())
            
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards)
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
        
        self.policy_old.load_state_dict(self.policy.state_dict())

class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    
    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

def main():
    env = SimpleEnv()
    state_dim = 1  # 因為我們的狀態是一個單一的數字
    action_dim = 2
    
    max_episodes = 10000
    max_timesteps = 500
    update_timestep = 2000
    
    lr = 0.002
    gamma = 0.99
    eps_clip = 0.2
    K_epochs = 4
    
    ppo = PPO(state_dim, action_dim, lr, gamma, eps_clip, K_epochs)
    memory = Memory()
    
    timestep = 0
    
    for i_episode in range(1, max_episodes+1):
        state = env.reset()
        for t in range(max_timesteps):
            timestep += 1
            
            action = ppo.select_action(state)
            next_state, reward, done, _ = env.step(action)
            print(f'\nEpisodes = {i_episode}, t = {t}, state = {state.item()}, action = {action}, reward = {reward}, next_state = {next_state.item()}, terminated = {done}')
            state = next_state
                
            memory.states.append(torch.FloatTensor(state))
            memory.actions.append(torch.tensor(action))
            memory.logprobs.append(torch.tensor(0.0))  # Placeholder, not used in this simple version
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            
            if timestep % update_timestep == 0:
                ppo.update(memory)
                memory.clear_memory()
                timestep = 0
            
            if done:
                break
        
        if i_episode % 500 == 0:
            print(f'Episode {i_episode}\tAverage Length: {t+1}')

if __name__ == '__main__':
    main()