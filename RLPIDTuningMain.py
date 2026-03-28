from ModelSource import *
from PID.PIDSource import *
from RLLib.DuelingDQN import DuelingDQNAgent
from RLLib.utitly import *

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

  
class PIDController():
    ## ----- 建立PID與設定(初始化)參數 ---- ##
    def __init__(self, PB, Ti, Td):
        self.PID = PIDRegulation()
        self.PID.setTime(PB, Ti, Td)
        self.PID.setControlPeriod(1)
        self.PID.setDeadBand(0)
        self.PID.setPVSteadyState(0)
        self.PID.setMVSteadyState(0)
        self.PID.setPIDAWRMINMAX(min=0.0, max=100.0)    # 設定積分飽和上、下界線
        self.PID.DeadBand = 0.0
        self.PID.MV_Delta = 100.0
        self.PID.LastOneError = 0.0
        self.PID.LastTwoError = 0.0
        self.PID.PV_LastOne = 0.0  ## initial one
        self.PID.PV_LastTwo = 0,0  ## initial one
        self.PID.PIDMode = PIDMODE.PID
        self.PID.PIDCalType = PIDCALTYPE.VELOCITY

    def Calculate(self, SV, PV, MV):
        ##---- Input range convert ----##
        current_sv = self.PID.calRangeConvert(SV, 0.0, 100.0, 0.0, 100.0)
        current_pv = self.PID.calRangeConvert(PV, 0.0, 100.0, 0.0, 100.0)
        current_mv = self.PID.calRangeConvert(MV, 0.0, 100.0, 0.0, 100.0)
        
        ##---- PID calculate ----##
        self.PID.PV = PV
        self.PID.LastOneMV = current_mv
        
        ## choice PID type and mode
        self.PID.Error = self.PID.calError(current_sv, current_pv)
        if self.PID.DeadBand != 0 or abs(self.PID.Error) >= self.PID.DeadBand / 100 * (100.0-0.0): 
            if self.PID.PIDCalType == PIDCALTYPE.VELOCITY:     
                # print('calPIDVelocityMV')   
                current_mv = self.PID.calPIDVelocityMV()
                pass
            elif self.PID.PIDCalType == PIDCALTYPE.POSITION:        
                # print('calPIDPositionMV')
                #---- AWR Process Start ---- AWR=>Anti-Reset Windup #
                if self.PID.LastOneMV > self.PID.AWRMax:    # 當LastOneMV > AWRMax(操作上限)且Error < 0，才進行積分誤差累加
                    if self.PID.Error <= 0:
                        self.PID.IntegralError += self.PID.checkError(self.PID.Error)    # checkError主要檢查當Error 若大於 self.beta(最大誤差值)，則不累計此誤差
                elif self.PID.LastOneMV < self.PID.AWRMin:   # 當LastOneMV < AWRMax(操作下限)且Error > 0，才進行積分誤差累加
                    if self.PID.Error > 0:     
                        self.PID.IntegralError += self.PID.checkError(self.PID.Error)
                else:
                    self.PID.IntegralError += self.PID.checkError(self.PID.Error)        
                #---- AWR Process End ----#
                current_mv = self.PID.calPIDPositionMV()
                pass
            pass
        
        current_mv = self.PID.checkMV(current_mv, 0.0, 100.0)
        
        ##---- Output range convert ----##
        SP = self.PID.calRangeConvert(current_sv, 0.0, 100.0, 0.0, 100.0)
        PV = self.PID.calRangeConvert(current_pv, 0.0, 100.0, 0.0, 100.0)
        MV = self.PID.calRangeConvert(current_mv, 0.0, 100.0, 0.0, 100.0)    
        
        ##---- Update ----##
        self.PID.LastTwoError = self.PID.LastOneError
        self.PID.LastOneError = self.PID.Error
        self.PID.PV_LastTwo = self.PID.PV_LastOne
        self.PID.PV_LastOne = self.PID.PV
        return SP, PV, MV
    
    def reset(self, pv_ss=0):        
        self.PID.PV = pv_ss
        self.PID.PV_LastOne = pv_ss
        self.PID.PV_LastTwo = pv_ss
        self.PID.LastOneError = 0.0
        self.PID.LastTwoError = 0.0        


class SimulatorEnv():
    def __init__(self):
        self.sv_ss = 50.0
        self.pv_ss = 50.0
        self.mv_ss = 50.0
        self.PB = 20.0
        self.Ti = 0.0
        self.Td = 0.0
        self.StepMax = 300
        self.ActionSpace = [-0.5, -0.1, 0, 0.1, 0.5]
        
        ## Create model
        self.m = ModelSource()
        self.m.Kp = 0.5
        self.m.tau = 75.0
        self.m.theta = 5.0
        self.m.y0 = self.pv_ss
        self.m.y = 0.0        
        
        ## Create PID Controller
        self.pid = PIDController(PB=self.PB, Ti=self.Ti, Td=self.Td)
        self.pid.PID.PV = self.pv_ss
        self.pid.PID.PV_LastOne = self.pv_ss
        self.pid.PID.PV_LastTwo = self.pv_ss        
        
    def step(self, action, SaveFlag=True):
        ## Start process and control 
        self.PB += self.ActionSpace[action]        
        self.pid.PID.setTime(PB=self.PB, Ti=self.Ti, Td=self.Td)

        self.m.reset()
        self.pid.reset(self.pv_ss)        
        SVList = np.zeros(self.StepMax)
        PVList = np.zeros(self.StepMax)
        MVList = np.zeros(self.StepMax)
        sv = self.sv_ss
        pv = self.pv_ss
        mv = self.mv_ss
        for i in range(self.StepMax):
            # sv = pv if i < 20 else sv+np.random.randint(-5, 5) if i % 20 == 0 else sv
            sv = self.sv_ss if i < 50 else  55 if i < 175 else 45
            sv, pv, mv = self.pid.Calculate(sv, pv, mv)
            self.m.y = self.m.solver(mv-self.mv_ss)[-1][0]    
            pv = float(self.m.y) + self.pv_ss    
            if i == 125:
                pv += 3
                self.m.y += 3
            if i == 250:
                pv -= 3
                self.m.y -= 3           
            
            #---- update parameters ----#
            SVList[i] = sv
            PVList[i] = pv
            MVList[i] = mv
            # pid_result_plot(SVList, PVList, MVList)
            pass
        
        reward = self.reward(SVList, PVList)
        # pid_result_plot(SVList, PVList, MVList)
        if SaveFlag:
            np.savetxt(r'Result/PB={}_Ti={}_Td={}_Reward={}.csv'.format((self.PB), (self.Ti), (self.Td), reward), np.array([SVList, PVList, MVList]).T, delimiter=',', fmt='%.2f')
        return ((self.PB), (self.Ti), (self.Td)), reward, False, {}
    
    def reset(self, PB=20, Ti=60, Td=50):
        self.PB = PB
        self.Ti = Ti
        self.Td = Td
        self.pid.PID.setTime(PB=PB, Ti=Ti, Td=Td)

        return (self.PB, self.Ti, self.Td)
    
    def reward(self, SVList, PVList):
        reward = float(-np.sum((np.square(SVList - PVList))))
        return reward
    
    def sim(self, PB, Ti, Td):
        self.reset(PB, Ti, Td)
        self.m.reset()
        self.pid.reset(self.pv_ss)        
        SVList = np.zeros(self.StepMax)
        PVList = np.zeros(self.StepMax)
        MVList = np.zeros(self.StepMax)      
        sv = self.sv_ss
        pv = self.pv_ss
        mv = self.mv_ss          
        for i in range(self.StepMax):
            # sv = pv if i < 20 else sv+np.random.randint(-5, 5) if i % 20 == 0 else sv
            sv = self.sv_ss if i < 50 else  55 if i < 175 else 45
            sv, pv, mv = self.pid.Calculate(sv, pv, mv)
            self.m.y = self.m.solver(mv-self.mv_ss)[-1][0]    
            pv = float(self.m.y) + self.pv_ss    
            if i == 125:
                pv += 3
                self.m.y += 3
            if i == 250:
                pv -= 3
                self.m.y -= 3           
            
            #---- update parameters ----#
            SVList[i] = sv
            PVList[i] = pv
            MVList[i] = mv        
            pass
        pid_result_plot(SVList, PVList, MVList)
        pass
   
 
if __name__ == "__main__":
    env = SimulatorEnv()
    agent = DuelingDQNAgent(n_actions=5, n_observations=3)
    episode_durations = []
    episodes = 500
    t_step = 200    
    SaveFlag = False
    
    env.sim(7.8, 18.4, 0.0)
    pass
    
    
    PBList = []
    TiList = []
    TdList = []
    RwList = []    # add reward list
    for i_episode in range(episodes):
        state = env.reset(PB=50, Ti=0.0, Td=0.0)
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)        
        PBList = []
        TiList = []
        TdList = []
        RwList = []    # add reward list
        for t in range(t_step):
            action = agent.select_action(state)
            observation, reward, terminated, _ = env.step(action.item(), SaveFlag=False)
            done = terminated
            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
            agent.memory.push(state, action, next_state, torch.tensor([reward]))
            state = next_state
            
            agent.optimize_model()
            
            if t % 10 == 0:
                target_net_state_dict = agent.target_net.state_dict()
                policy_net_state_dict = agent.policy_net.state_dict()
                for key in policy_net_state_dict:
                    target_net_state_dict[key] = policy_net_state_dict[key] * agent.TAU + target_net_state_dict[key] * (1 - agent.TAU)
                agent.target_net.load_state_dict(target_net_state_dict)
                print("t={}, State={}, Reward={}".format(t, state, reward))
            
            if done or t == t_step - 1:
                episode_durations.append(t + 1)
                plot_durations(episode_durations)
                break   
            
            PBList.append(env.PB)
            TiList.append(env.Ti)
            TdList.append(env.Td)
            RwList.append(reward.item())         
            pass
                    
        if i_episode % 10 == 0:
            print(f"Episode {i_episode}/{episodes}")
            print("State={}, Reward={}".format(state, reward))
            pass
        np.savetxt(r'Result/i_episode={}_Reward={}.csv'.format((i_episode), reward), np.array([PBList, TiList, TdList, RwList]).T, delimiter=',', fmt='%.2f')
        pass
    
    print('Complete')
    plt.ioff()
    plt.show()    
    
    
    
    
    
    
    
    
    
    
    
    
    # # sim = SimulatorEnv()
    # # agent = DuelingDQNAgent()
    # # PBList = [100, 50, 25, 15, 5, 2, 1]
    # # for i in range(len(PBList)):
    # #     sim.reset(PB=PBList[i], Ti=0.0, Td=0.0)
    # #     SVList, PVList, MVList = sim.step()
    # #     pid_result_plot(SVList, PVList, MVList, i)
    # # pass
    
    
    
    
    
    # ## set parameters
    # StepMax = 200
    # pv_ss = 50.0
    # mv_ss = 30.0
    
    # ## Create model
    # m = ModelSource()
    # m.Kp = 1.2
    # m.tau = 25.0
    # m.y0 = pv_ss
    # m.y = 0.0
    


    # # ## Start process and control 
    # # SVList = []
    # # PVList = []
    # # MVList = [] 
    # # sv = 0.0
    # # pv = pv_ss
    # # mv = mv_ss
    
    # # for i in range(StepMax):
    # #     sv = pv if i < 20 else sv+np.random.randint(-5, 5) if i % 20 == 0 else sv
    # #     sv = pv if i < 20 else  55 if i < 110 else 50
    # #     if i > 20:
    # #         pass
    # #     sv, pv, mv = pid.Calculate(sv, pv, mv)
    # #     m.y = m.solver(mv-mv_ss)[-1][0]    
    # #     pv = float(m.y) + pv_ss     
        
    # #     #---- update parameters ----#
    # #     SVList.append(sv)
    # #     PVList.append(pv)
    # #     MVList.append(mv)
    # #     pass
   
    # # # plot results
    # # pid_result_plot(SVList, PVList, MVList)
    
        
        
        
    # # for i in range(StepMax):
    # #     mv = 0 if i < 20 else 10 #np.random.randint(0, 10) if i % 20 == 0 else mv
    # #     m.y = m.solver(mv)[-1][0]
    # #     pv = m.y
        
    # #     #---- update parameters ----#
    # #     SVList.append(sv)
    # #     PVList.append(pv_ss+pv)
    # #     MVList.append(mv_ss+mv)
    # #     pass
   
    # # # plot results
    # # result_plot(PVList, MVList)