import numpy as np
import gym
from gym.spaces import Discrete

class SnakeEnv(gym.Env):
    SIZE = 100
    def __init__(self, ladder_num, dices, output=True):
        self.ladder_num = ladder_num
        self.dices = dices
        self.ladders = dict(np.random.randint(1, self.SIZE, size=(self.ladder_num, 2)))
        self.observation_space=Discrete(self.SIZE + 1)
        self.action_space=Discrete(len(dices))
        self.pos = 1
        self.output = output

        temp_dict = {}
        for k, v in self.ladders.items():
            temp_dict[v] = k
        self.ladders.update(temp_dict)

        print('ladders info : {}'.format(self.ladders.items()))
        print('dice ranges : {}'.format(self.dices))
        print('pos : {}'.format(self.pos))

    def reset(self):
        self.pos = 1
        return self.pos

    def step(self, a):
        step = np.random.randint(0, self.dices[a]) + 1
        self.pos += step

        if self.pos == 100:
            return 100, 100, 1, step

        elif self.pos > 100:
            self.pos = 200 - self.pos

        if self.output:
            print("Step = {}, Next_State = {}, Reward = {}, terminate = {}".format(step, self.pos, 0, 0))

        if self.pos in self.ladders:
            self.pos = self.ladders[self.pos]
            if self.output:
                print('ladders switch')
                print("Switch To Next_State = {}".format(self.pos))

        return self.pos, -1, 0, step

        # if self.pos in list(self.ladders.keys()) + list(self.ladders.values()):
        #     print("Step = {}, State = {}, Reward = {}, terminate = {}".format(step, self.pos, 0, 0))
        #     for item in list(self.ladders.items()):
        #         if self.pos in item:
        #             print("get ladder : {}".format(item))
        #             if self.pos == item[0]:
        #                 self.pos = item[1]
        #             else:
        #                 self.pos = item[0]
        # return self.pos, -1, 0, step

    def reward(self, s):
        if s == 100:
            return 10
        else:
            return -1

class TableAgent(object):
    def __init__(self, env):
        self.s_len = env.observation_space.n
        self.a_len = env.action_space.n
        self.r = [env.reward(s) for s in range(0, self.s_len)]
        self.pi = np.array([0 for s in range(0, self.s_len)])
        self.p = np.zeros([self.a_len, self.s_len, self.s_len], dtype=np.float32)
        self.ladders = env.ladders

        for i, dice in enumerate(env.dices):
            prob = 1.0 / dice
            for src in range(1, 100):
                step = np.arange(dice)
                step += src
                step = np.piecewise(step, [step > 100, step <= 100],
                    [lambda x: 200 - x, lambda x: x])
                step = self.ladder_move(step)
                for dst in step:
                    self.p[i, src, dst] = prob
        self.p[:, 100, 100] = 1
        self.value_pi = np.zeros((self.s_len))
        self.value_q = np.zeros((self.s_len, self.a_len))
        self.gamma = 0.8

    def ladder_move(self, step):
        for i in range(len(step)):
            if step[i] in self.ladders:
                step[i] = self.ladders[step[i]]
        return step

    def play(self, state):
        return self.pi[state]

class ModelFreeAgent(object):
    def __init__(self, env):
        self.s_len = env.observation_space.n
        self.a_len = env.action_space.n

        self.pi = np.array([0 for s in range(0, self.s_len)])
        self.value_q = np.zeros((self.s_len, self.a_len))
        self.value_n = np.zeros((self.s_len, self.a_len))
        self.gamma = 0.8

    def play(self, state, epsilon = 0):
        if np.random.rand() < epsilon:
            return np.random.randint(self.a_len)
        else:
            return self.pi[state]

def eval_game(env, policy):
    state = env.reset()
    return_val = 0
    while True:
        if isinstance(policy, TableAgent) or isinstance(policy, ModelFreeAgent):
            act = policy.play(state)
        elif isinstance(policy, list):
            act = policy[state]
        else:
            raise EOFError('Illegal policy')
        state, reward, terminate, _ = env.step(act)
        # print state
        return_val += reward
        if terminate:
          break
    return return_val

if __name__ == '__main__':
    env = SnakeEnv(10, [3, 6])
    agent = TableAgent(env)

    env.reset()
    sum_reward = 0
    count = 1
    while True:
        state, reward, terminate, step = env.step(0)
        sum_reward += reward
        count += 1
        if terminate == 1:
            print("Total Reward = {}".format(sum_reward))
            print("Total Count = {}".format(count))
            break
        




        
# # import numpy as np
# # import gym
# # from gym.spaces import Discrete

# # class SnakeEnv(gym.Env):
# #     SIZE = 100
# #     def __init__(self, ladder_num, dices, output=True):
# #         self.ladder_num = ladder_num
# #         self.dices = dices
# #         self.ladders = dict(np.random.randint(1, self.SIZE, size=(self.ladder_num, 2)))
# #         self.observation_space=Discrete(self.SIZE + 1)
# #         self.action_space=Discrete(len(dices))
# #         self.pos = 1
# #         self.output = output

# #         temp_dict = {}
# #         for k, v in self.ladders.items():
# #             temp_dict[v] = k
# #         self.ladders.update(temp_dict)

# #         print('ladders info : {}'.format(self.ladders.items()))
# #         print('dice ranges : {}'.format(self.dices))
# #         print('pos : {}'.format(self.pos))

# #     def reset(self):
# #         self.pos = 1
# #         return self.pos

# #     def step(self, a):
# #         step = np.random.randint(0, self.dices[a]) + 1
# #         self.pos += step

# #         if self.pos == 100:
# #             return 100, 100, 1, step

# #         elif self.pos > 100:
# #             self.pos = 200 - self.pos

# #         if self.output:
# #             print("Step = {}, Next_State = {}, Reward = {}, terminate = {}".format(step, self.pos, 0, 0))

# #         if self.pos in self.ladders:
# #             self.pos = self.ladders[self.pos]
# #             if self.output:
# #                 print('ladders switch')
# #                 print("Switch To Next_State = {}".format(self.pos))

# #         return self.pos, -1, 0, step

# #         # if self.pos in list(self.ladders.keys()) + list(self.ladders.values()):
# #         #     print("Step = {}, State = {}, Reward = {}, terminate = {}".format(step, self.pos, 0, 0))
# #         #     for item in list(self.ladders.items()):
# #         #         if self.pos in item:
# #         #             print("get ladder : {}".format(item))
# #         #             if self.pos == item[0]:
# #         #                 self.pos = item[1]
# #         #             else:
# #         #                 self.pos = item[0]
# #         # return self.pos, -1, 0, step

# #     def reward(self, s):
# #         if s == 100:
# #             return 100
# #         else:
# #             return -1

# # class TableAgent(object):
# #     def __init__(self, env):
# #         self.s_len = env.observation_space.n
# #         self.a_len = env.action_space.n
# #         self.r = [env.reward(s) for s in range(0, self.s_len)]
# #         self.pi = np.array([0 for s in range(0, self.s_len)])
# #         self.p = np.zeros([self.a_len, self.s_len, self.s_len], dtype=np.float32)
# #         self.ladders = env.ladders

# #         for i, dice in enumerate(env.dices):
# #             prob = 1.0 / dice
# #             for src in range(1, 100):
# #                 step = np.arange(dice)
# #                 step += src
# #                 step = np.piecewise(step, [step > 100, step <= 100],
# #                     [lambda x: 200 - x, lambda x: x])
# #                 step = self.ladder_move(step)
# #                 for dst in step:
# #                     self.p[i, src, dst] = prob
# #         self.p[:, 100, 100] = 1
# #         self.value_pi = np.zeros((self.s_len))
# #         self.value_q = np.zeros((self.s_len, self.a_len))
# #         self.gamma = 0.8

# #     def ladder_move(self, step):
# #         for i in range(len(step)):
# #             if step[i] in self.ladders:
# #                 step[i] = self.ladders[step[i]]
# #         return step

# #     def play(self, state):
# #         return self.pi[state]

# # class ModelFreeAgent(object):
# #     def __init__(self, env):
# #         self.s_len = env.observation_space.n
# #         self.a_len = env.action_space.n

# #         self.pi = np.array([0 for s in range(0, self.s_len)])
# #         self.value_q = np.zeros((self.s_len, self.a_len))
# #         self.value_n = np.zeros((self.s_len, self.a_len))
# #         self.gamma = 0.8

# #     def play(self, state, epsilon = 0):
# #         if np.random.rand() < epsilon:
# #             return np.random.randint(self.a_len)
# #         else:
# #             return self.pi[state]

# # def eval_game(env, policy):
# #     state = env.reset()
# #     return_val = 0
# #     while True:
# #         if isinstance(policy, TableAgent) or isinstance(policy, ModelFreeAgent):
# #             act = policy.play(state)
# #         elif isinstance(policy, list):
# #             act = policy[state]
# #         else:
# #             raise EOFError('Illegal policy')
# #         state, reward, terminate, _ = env.step(act)
# #         # print state
# #         return_val += reward
# #         if terminate:
# #           break
# #     return return_val

# # if __name__ == '__main__':
# #     env = SnakeEnv(10, [3, 6])
# #     agent = TableAgent(env)

# #     env.reset()
# #     sum_reward = 0
# #     count = 1
# #     while True:
# #         state, reward, terminate, step = env.step(0)
# #         sum_reward += reward
# #         count += 1
# #         if terminate == 1:
# #             print("Total Reward = {}".format(sum_reward))
# #             print("Total Count = {}".format(count))
# #             break
