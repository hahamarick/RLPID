from scipy.integrate import odeint
import numpy as np


class FirstOrderModel():
    def __init__(self) -> None:
        self.Kp = 0.5
        self.tau = 50.0
        self.theta = 3.0
        self.y = 0.0
        self.yss = 0.0
        self.delta_t = 0.1
        self.mean = 0.0
        self.std = 0.0
        pass

    def process(self, y, t, u, Kp=2.0, tau=1.0):
        # Kp = process gain
        # tau = process time constant
        dydt = -y/tau + Kp/tau * u
        return dydt
    
    def solver(self, u=0):
        return odeint(self.process, self.y, [0, self.delta_t], args=(u, self.Kp, self.tau)) + np.random.normal(self.mean, self.std)


class SecondOrderModel():
    def __init__(self):    
        # default process model
        self.Kp = 5.0
        self.tau = 2.0
        self.theta = 3.0
        self.zeta = 0.1
        self.y = [0.0, 0.0]
        self.yss = [0.0, 0.0]
        self.mean = [0.0, 0.0]
        self.std = [0.0, 0.0]        
        self.delta_t = 0.1

    def process(self, x,t,u,Kp,taus,zeta):
        # Kp = process gain
        # taus = second order time constant
        # zeta = damping factor
        # ts^2 dy2/dt2 + 2 zeta taus dydt + y = Kp u(t-thetap)
        y = x[0]
        dydt = x[1]
        dy2dt2 = (-2.0*zeta*taus*dydt - y + Kp*u)/taus**2
        return [dydt,dy2dt2]     

    def sovler(self, u=0):
        #    y = odeint(self.process, self.y, [0, self.delta_t], args=(u, ))
        return odeint(self.process, self.y, [0, self.delta_t], args=(u, self.Kp, self.taus, self.zeta))


class TankModelSource():
    def __init__(self) -> None:
        self.TankParameters = None
        self.h0 = 15    ## unit cm
        self.Area = np.pi * 1
        pass

    def TankLevelProcess(self, h, t, wi):
        ##############################
        # Variables descrip
        # h : high of tank
        # wi inlet mass flow
        ##############################
        g = 9.8
        # dhdt = (1/self.A1) * wi - (self.A2/self.A1) * np.sqrt(2 * g * h)
        dhdt = np.sqrt(2 * g * h)
        return dhdt


def FirstOrderSimulastor():
    m = FirstOrderModel()
    m.Kp = 1.25
    m.tau = 5.0
    m.theta = 0.0
    m.yss = 50.0
    m.delta_t = 0.1
    
    DelayCount = int(np.ceil(m.theta / m.delta_t)) 
    if m.theta != 0:
        u = [0] * DelayCount
    else:
        u = [0]

    ys = []
    mvs = []
    for i in range(150):
        if i < 20:
            mv = 0
            u.append(0)            
        else:
            mv = 1
            u.append(mv)
        # # y = odeint(m.process, m.y0, [0, m.delta_t], args=(u.pop(0), m.Kp, m.tau))
        # # y = m.solver(mv)
        y = odeint(m.process, m.y, [0, m.delta_t], args=(u.pop(0), m.Kp, m.tau)) + np.random.normal(m.mean, m.std)
        m.y = y[-1][0]
        #---- update parameters ----#
        ys.append(y[-1][0]+m.yss)
        mvs.append(mv)
        pass
   
    # plot results
    result_plot(ys, mvs)
    pass    

def SecondOrderSimuator():
    m = SecondOrderModel()
    m.Kp = 1.25
    m.tau = 5
    m.theta = 0.0
    m.zeta = 0.3
    m.delta_t = 0.1
    m.yss = [50.0, 50.0]
    # # print('Kp: ' + str(Kp))
    # # print('taus: ' + str(taus))
    # # print('zeta: ' + str(zeta))
    # specify number of steps
    
    DelayCount = int(np.ceil(m.theta / m.delta_t)) 
    if m.theta != 0:
        u = [0] * DelayCount
    else:
        u = [0]

    ys = []
    mvs = []
    for i in range(550):
        if i < 1:
            mv = 0
            u.append(0)            
        else:
            mv = 1
            u.append(mv)
        # # y = odeint(m.process, m.y0, [0, m.delta_t], args=(u.pop(0), m.Kp, m.tau))
        # # y = m.solver(mv)
        y = odeint(m.process, m.y, [0, m.delta_t], args=(u.pop(0), m.Kp, m.tau, m.zeta)) + np.random.normal(m.mean, m.std)
        #  y = odeint(process,pv[i], [0,delta_t], args= (op[iop], Kp, taus, zeta))
        m.y = y[-1]
        
        #---- update parameters ----#
        ys.append(y[-1][0]+m.yss)
        mvs.append(mv)
        pass    
    
       
    # plot results
    result_plot(ys, mvs)
    pass
        
    
    # ns = len(t)-1
    # delta_t = self.delta_t
    # # storage for recording values
    # op = np.zeros(ns+1)  # controller output
    # pv = np.zeros((ns+1, 2))  # process variable
    # # step input
    # op[1:] = 1.0
    # # Simulate time delay
    # ndelay = int(np.ceil(thetap / delta_t)) 
    # # loop through time steps    
    # for i in range(0, ns):
    #     # implement time delay
    #     iop = max(0, i - ndelay)
    #     inputs = (op[iop], Kp, taus, zeta)
    #     y = odeint(self.process, pv[i], [0,delta_t], args=(u, self.Kp, self.taus, self.zeta))
    #     pv[i+1] = y[-1]
    # return (pv, op) 


if __name__ == "__main__":
    from PID.PIDController import result_plot
    import matplotlib.pyplot as plt    
    
    # FirstOrderSimulastor()
    SecondOrderSimuator()
    pass
    
    



# # if __name__ == "__main__":
    # # # m = TankModelSource()
    # # # delta_t = 1
    # # # wi = 1

    # # # hs = []
    # # # wis = []
    # # # for i in range(100):    
    # # #     if  i > 50:
    # # #         wi = 20
    # # #         pass

    # # #     h = odeint(m.TankLevelProcess, m.h0, [0, delta_t], args=(wi,))
    # # #     m.h0 = h[-1][0]

    # # #     hs.append(h[-1][0])
    # # #     wis.append(wi)
    # # #     pass
    
    # # # print(hs)
    # # # result_plot(hs, wis)




# if __name__ == "__main__":
#     Kp = 2.5
#     tau = 1.0
#     theta = 0
#     tf = 15.0                 # final time for simulation
#     nsteps = 1001             # number of time steps
#     delta_t = tf/(nsteps-1)   # how long is each time step?
#     ts = np.linspace(0, tf, nsteps) # linearly spaced time vector
#     u = 0
    
#     # simulate step test operation
#     step = np.zeros(nsteps) # u = valve % open
#     step[int(1/tf * nsteps):] = 2.0       # step up pedal position
#     # velocity initial condition
#     y0 = 0.0
#     ndelay = int(np.ceil(theta / delta_t)) 
#     # for storing the results
#     ys = np.zeros(nsteps)
#     for i in range(nsteps-1):
#         if i - ndelay < 0:
#             u = u
#         else:
#             u = step[i-ndelay]
            

        
#         y = odeint(process, y0, [0, delta_t], args=(u, Kp, tau))
#         y0 = y[-1]   # take the last value
#         ys[i+1] = y0 # store the velocity for plotting

#     # plot results
#     plt.subplot(2,1,1)
#     plt.plot(ts,ys,'b-',linewidth=3)
#     plt.ylabel('Process Output')
#     plt.legend(['PV'],loc=2)
#     plt.subplot(2,1,2)
#     plt.plot(ts,step,'r--',linewidth=3)
#     plt.ylabel('Gas Pedal')    
#     plt.legend(['Process Input'])
#     plt.xlabel('U')
#     plt.show()
#     pass






    # # specify number of steps
    # ns = 100
    # # define time points
    # t = np.linspace(0,ns/10.0,ns+1)

    # # calculate step response
    # model.Kp = 2.5
    # model.taup = 2.0
    # model.thetap = 3.0
    # (pv,op) = calc_response(t,model)

    # pv2 = np.zeros(len(t))
    # for i in range(len(t)):
    #     pv2[i] = model.Kp * (1.0 - np.exp(-(t[i]-model.thetap-1.0)/model.taup))*2.0

    # pv3 = np.zeros(len(t))
    # for i in range(len(t)):
    #     pv3[i] = model.Kp * (1.0 - np.exp(-(t[i]-1.0)/model.taup))*2.0

    # plt.figure(1)

    # plt.subplot(2,1,1)
    # frame1 = plt.gca()
    # frame1.axes.get_xaxis().set_visible(False)
    # plt.plot(t,pv3,'r--',linewidth=1,label=r'$y(t)$')
    # plt.plot(t,pv2,'k.-',linewidth=2,label=r'$y(t-\theta_p)$')
    # plt.plot([0,4,4.0001,10],[0,0,1,1],'g:',linewidth=3,label=r'$S(t- \theta _p)$')
    # plt.plot(t,pv,'b-',linewidth=4,label=r'$x(t)$')
    # plt.legend(loc='best')
    # plt.ylabel('Process Output')
    # plt.ylim([-4,5])

    # plt.subplot(2,1,2)
    # frame1 = plt.gca()
    # frame1.axes.get_xaxis().set_visible(False)
    # plt.plot(t,op,'r-',linewidth=3,label=r'$u(t)$')
    # plt.plot(t+3.0,op,'k--',linewidth=3,label=r'$u(t-\theta_p)$')
    # plt.ylim([-0.1,2.1])
    # plt.xlim([0,10])
    # plt.legend(loc='best')
    # plt.ylabel('Process Input')

    # plt.xlabel('Time')

    # plt.savefig('output.png')
    # plt.show()
    # pass