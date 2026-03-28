from SnakeEnv import SnakeEnv
from DuelingDQN import DuelingDQNAgent
from collections import namedtuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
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
    action_list = [1, 2, 3, 4, 5]
    env = SnakeEnv(3, action_list, output=False)
    agent = DuelingDQNAgent(n_actions=len(action_list), n_observations=1)
    episode_durations = [-1]
    episodes = 1000
    t_step = 200
    for i_episode in range(episodes):
        # Initialize the environment and get its state
        env.reset()
        state = torch.tensor([env.pos], dtype=torch.float32, device=device).unsqueeze(0)
        actionList = [-1] * t_step
        for t in range(t_step):    
            ## epsiode start
            action = agent.select_action(state)
            observation, reward, terminated, _  = env.step(action.item())
            reward = torch.tensor([reward])
            # next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            next_state = torch.tensor([observation], dtype=torch.float32, device=device).unsqueeze(0)

            ## Store the transition in memory
            agent.memory.push(state, action, next_state, reward)
            print(f'Episodes = {i_episode}, t = {t}, state = {state.item()}, action = {action.item()}, reward = {reward.item()}, next_state = {next_state.item()}, terminated = {terminated}')

            ## Environment move to the next state
            state = next_state
            # env.state = next_state.item()
            
            ## Perform one step of the optimization (on the policy network)
            agent.optimize_model()

            # Soft update of the target network's weights
            # θ′ ← τ θ + (1 −τ )θ′
            if (t+1) % 20 == 0:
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
            actionList[t] = action.item()
            pass
        print(actionList)
        pass
    
    print('Complete')
    print('ladders info : {}'.format(env.ladders.items()))
    print('dice ranges : {}'.format(env.dices))
    plt.ioff()
    plt.show()