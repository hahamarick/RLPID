import numpy as np


class RewardSource():
    def __init__(self):
        self.w = 1.0
        self.e_threshold = 0.1

    def CalRewardR0(self, e):
        return -(np.sum(np.abs(np.array(e))))

    def CalRewardR1(self, e):
        return self.CalRewardR0(e) -(np.sum(np.array(e)**2))

    def CalRewardR2(self, e):
        return self.CalRewardR1(e) - self.w * np.max([np.abs(e[-1]) - self.e_threshold, 0])**2

    def CalRewardR3(self, e):
        return -np.abs(e[-1]) - e[-1]**2 - np.max([np.abs(e[-1]) - self.e_threshold, 0])**2 + 30 * np.min([np.abs(e[-1]), 0.5])**2

    def CalReward(self, e):
        return self.CalRewardR1(e) + self.CalRewardR2(e[-1]) + self.CalRewardR3(e[-1])


if __name__ == "__main__":
    e = [1, -1, 2, -3]
    reward = RewardSource()
    r0 = reward.CalRewardR0(e)
    r1 = reward.CalRewardR1(e)
    r2 = reward.CalRewardR2(e)
    r3 = reward.CalRewardR3(e)
    print(r1, r2, r3)
    pass