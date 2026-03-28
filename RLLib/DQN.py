"""
Ref : https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""

import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import time


# set up matplotlib
is_ipython = 'inline' in matplotlib.get_backend()
if is_ipython:
    from IPython import display

plt.ion()


# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


# 创建一个简单的自定义环境
class SimpleEnv:
    def __init__(self):
        self.state = 0
        self.state_done = 0
    
    def reset(self):
        # self.state = 0
        self.state = (random.randrange(21) - 10)
        self.state_done = 0
        return self.state
    
    def step(self, action):
        if random.randrange(10) < random.randrange(10):
            self.state += (random.randrange(11) - 5)
            pass
        if action == 0:
            self.state -= 1
        else:
            self.state += 1
        
        reward = 1 if self.state == 0 else -1
        if self.state >= 50 or self.state <= -50 or self.state == 0:
            self.state_done = 1
            pass
        return self.state, reward, self.state_done, {}
    pass


class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
        self.Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))    

    def push(self, *args):
        self.memory.append(self.Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    pass
    
    
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions, device=None):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128, device=device)
        self.layer2 = nn.Linear(128, 64, device=device)
        self.layer3 = nn.Linear(64, 32, device=device)
        self.layer4 = nn.Linear(32, n_actions, device=device)

    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = F.relu(self.layer3(x))
        return self.layer4(x)
    pass
    

class DQNAgent:
    # def __init__(self, n_actions=2, n_observations=1, device=None):
    #     self.n_actions = n_actions
    #     self.n_observations = n_observations        
    #     self.BATCH_SIZE = 128
    #     self.GAMMA = 0.99
    #     self.EPS_START = 0.9
    #     self.EPS_END = 0.05
    #     self.EPS_DECAY = 1000
    #     self.TAU = 0.005
    #     self.LR = 1e-4
    #     self.steps_done = 0
    #     ## initialize NN
    #     self.policy_net = DQN(self.n_observations, self.n_actions, device)
    #     self.target_net = DQN(self.n_observations, self.n_actions, device)
    #     self.target_net.load_state_dict(self.policy_net.state_dict()) 
    #     self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.LR, amsgrad=True)
    #     self.memory = ReplayMemory(10000)
        
    #     self.device = device or torch.device("cpu")
    #     pass
    def __init__(self, n_actions=2, n_observations=1, device=None):
        self.device = device or torch.device("cpu")

        self.n_actions = n_actions
        self.n_observations = n_observations
        self.BATCH_SIZE = 128
        self.GAMMA = 0.99
        self.EPS_START = 0.9
        self.EPS_END = 0.05
        self.EPS_DECAY = 1000
        self.TAU = 0.005
        self.LR = 1e-4
        self.steps_done = 0        

        self.policy_net = DQN(self.n_observations, self.n_actions).to(self.device)
        self.target_net = DQN(self.n_observations, self.n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.LR, amsgrad=True)
        self.memory = ReplayMemory(10000)
        
    def select_action(self, state, action_random_flat=False):
        state = state.to(self.device)
        
        sampling_value = random.random()
        eps_threshold = self.EPS_END + (self.EPS_START - self.EPS_END) * \
            math.exp(-1. * self.steps_done / self.EPS_DECAY)
        self.steps_done += 1
        if sampling_value > eps_threshold:
            if (random.randrange(100) < random.randrange(1)) and action_random_flat:
                print("Random action!")
                return torch.tensor([random.randrange(self.n_actions)], dtype=torch.long)
            else:
                with torch.no_grad():
                    # t.max(1) will return the largest column value of each row.
                    # second column on max result is index of where max element was
                    # found, so we pick action with the larger expected reward.
                    # return self.policy_net(state).max(1).indices.view(1, 1)
                    return torch.tensor([torch.argmax(self.policy_net(state)).item()])
                pass
        else:
            return torch.tensor([random.randrange(self.n_actions)], dtype=torch.long)

    # # def optimize_model(self):
    # #     if len(self.memory) < self.BATCH_SIZE:
    # #         return
    # #     transitions = self.memory.sample(self.BATCH_SIZE)
    # #     # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # #     # detailed explanation). This converts batch-array of Transitions
    # #     # to Transition of batch-arrays.
    # #     batch = self.memory.Transition(*zip(*transitions))

    # #     # Compute a mask of non-final states and concatenate the batch elements
    # #     # (a final state would've been the one after which simulation ended)
    # #     non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
    # #                                         batch.next_state)), device=device, dtype=torch.bool)
    # #     non_final_next_states = torch.cat([s for s in batch.next_state
    # #                                                 if s is not None])
    # #     state_batch = torch.cat(batch.state)
    # #     action_batch = torch.cat(batch.action)
    # #     reward_batch = torch.cat(batch.reward)

    # #     # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # #     # columns of actions taken. These are the actions which would've been taken
    # #     # for each batch state according to policy_net
    # #     # 如果 action_batch 是一维的，需要将其转换为二维
    # #     if state_batch.dim() == 1:
    # #         state_batch = action_batch.unsqueeze(1)
    # #     if action_batch.dim() == 1:
    # #         action_batch = action_batch.unsqueeze(1)        
    # #     state_action_values = self.policy_net(state_batch.float()).gather(1, action_batch)

    # #     # Compute V(s_{t+1}) for all next states.
    # #     # Expected values of actions for non_final_next_states are computed based
    # #     # on the "older" target_net; selecting their best reward with max(1).values
    # #     # This is merged based on the mask, such that we'll have either the expected
    # #     # state value or 0 in case the state was final.
    # #     next_state_values = torch.zeros(self.BATCH_SIZE)
    # #     next_state_values = next_state_values.unsqueeze(1)     
    # #     with torch.no_grad():
    # #         if non_final_next_states.dim() == 1:
    # #             non_final_next_states = non_final_next_states.unsqueeze(1)
    # #         next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1).values.unsqueeze(1)
    # #     # Compute the expected Q values
    # #     expected_state_action_values = reward_batch.unsqueeze(1) + (self.GAMMA * next_state_values)

    # #     # Compute Huber loss
    # #     criterion = nn.SmoothL1Loss()
    # #     loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # #     # Optimize the model
    # #     self.optimizer.zero_grad()
    # #     loss.backward()
    # #     # In-place gradient clipping
    # #     torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
    # #     self.optimizer.step()
    # #     pass
    # # pass

    def optimize_model(self):
        if len(self.memory) < self.BATCH_SIZE:
            return

        transitions = self.memory.sample(self.BATCH_SIZE)
        batch = self.memory.Transition(*zip(*transitions))

        # ---- 把 batch tensor 統一搬到 self.device ----
        state_batch = torch.cat(batch.state).to(self.device)              # [B, obs]
        action_batch = torch.cat(batch.action).to(self.device)            # [B] or [B,1]
        reward_batch = torch.cat(batch.reward).to(self.device)            # [B]
        next_state_batch = torch.cat(batch.next_state).to(self.device)    # [B, obs]

        # shape 修正：確保 state 是 [B, obs]、action 是 [B,1]
        if state_batch.dim() == 1:
            state_batch = state_batch.unsqueeze(1)
        if next_state_batch.dim() == 1:
            next_state_batch = next_state_batch.unsqueeze(1)
        if action_batch.dim() == 1:
            action_batch = action_batch.unsqueeze(1)

        # Q(s,a)
        state_action_values = self.policy_net(state_batch.float()).gather(1, action_batch)

        # V(s')
        with torch.no_grad():
            next_state_values = self.target_net(next_state_batch.float()).max(1).values.unsqueeze(1)

        expected_state_action_values = reward_batch.unsqueeze(1) + self.GAMMA * next_state_values

        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
    

def plot_durations():
    plt.figure(2)
    plt.clf()
    durations_t = torch.FloatTensor(episode_durations)
    plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy())
    # Take 100 episode averages and plot them too
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())

    plt.pause(0.001)  # pause a bit so that plots are updated
    if is_ipython:
        display.clear_output(wait=True)
        display.display(plt.gcf())
        pass
    pass


if __name__ == "__main__":
    ## Tesing environment
    env = SimpleEnv()
    if False:
        for i in range(10):
            env.reset()
            state = env.state
            print("Env reset!".upper())
            for j in range(50):
                action = random.randrange(2)
                observation, reward, terminated, _ = env.step(action)
                print(f"i = {i}, j = {j}, state = {state}, action = {action}, observation = {observation}, reward = {reward}, terminated = {terminated}")
                state = observation
                if terminated == 1:
                    break
                pass
            pass
        pass
    
    else:
        Transition = namedtuple('Transition',
                                ('state', 'action', 'next_state', 'reward'))
        # Get number of actions from gym action space
        env = SimpleEnv()
        agent = DQNAgent()
        episode_durations = []
        episodes = 200
        t_step = 150
        for i_episode in range(episodes):
            # Initialize the environment and get its state
            env.reset()
            state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
            for t in range(t_step):
                action = agent.select_action(state)
                observation, reward, terminated, _ = env.step(action.item())
                reward = torch.tensor([reward])
                # if terminated:
                #     next_state = None
                # else:
                #     next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                
                ## Store the transition in memory
                agent.memory.push(state, action, next_state, reward)
                print(f'\nEpisodes = {i_episode}, t = {t}, state = {state.item()}, action = {action.item()}, reward = {reward.item()}, next_state = {next_state.item()}, terminated = {terminated}')

                # Environment move to the next state
                state = next_state
                env.state = next_state.item()
                
                # Perform one step of the optimization (on the policy network)
                agent.optimize_model()

                # Soft update of the target network's weights
                # θ′ ← τ θ + (1 −τ )θ′
                if (t+1) % 10 == 0:
                    target_net_state_dict = agent.target_net.state_dict()
                    policy_net_state_dict = agent.policy_net.state_dict()
                    for key in policy_net_state_dict:
                        target_net_state_dict[key] = policy_net_state_dict[key]*agent.TAU + target_net_state_dict[key]*(1-agent.TAU)
                        pass
                    agent.target_net.load_state_dict(target_net_state_dict)
                    pass
                
                if terminated or (t==(t_step-1)):
                    episode_durations.append(t + 1)
                    plot_durations()
                    time.sleep(0.1)
                    break
                pass
            pass


        print('Complete')
        plt.ioff()
        plt.show()