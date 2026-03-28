import numpy as np

# 环境类保持不变
class SimpleEnv:
    def __init__(self):
        self.state = 0
        self.state_done = 0
    
    def reset(self):
        self.state = (np.random.randint(0, 21) - 10)
        self.state_done = 0
        return self.state
    
    def step(self, action):
        if np.random.randint(0, 100) < 10:
            self.state += np.random.randint(0, 5)
        if action == 0:
            self.state -= 1
        else:
            self.state += 1
        
        reward = 1 if self.state == 0 else -1
        if self.state >= 50 or self.state <= -50 or self.state == 0:
            self.state_done = 1
        return self.state, reward, self.state_done, {}
    

if __name__ == "__main__":    
    env = SimpleEnv()
    for i in range(10):
        env.reset()
        state = env.state
        print("Env reset!".upper())
        for j in range(50):
            action = np.random.randint(0, 2)
            observation, reward, terminated, _ = env.step(action)
            print(f"i = {i}, j = {j}, state = {state}, action = {action}, observation = {observation}, reward = {reward}, terminated = {terminated}")
            state = observation
            if terminated == 1:
                break
            pass
        pass
    pass