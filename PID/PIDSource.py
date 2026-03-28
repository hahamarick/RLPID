from enum import Enum

class PIDGAINTYPE(Enum):
    TIME = 0
    GAIN = 1
    pass

class PIDCALTYPE(Enum):
    POSITION = 0
    VELOCITY = 1
    pass

class PIDMODE(Enum):
    P = 0
    PI = 1
    PD = 2
    PID = 3
    pass

class PIDIOTYPE(Enum):
    NOTYPE = 0
    CURRENT_00_20 = 1
    CURRENT_04_20 = 2
    VOLTAGE_00_05 = 3
    VOLTAGE_00_10 = 4
    pass

class PIDTagInoformation():
    def __init__(self, Rawvalue=0.0) -> None:
        self.TagRawValue = Rawvalue
        self.TagValue = 0.0
        self.TagValueInputRangeMin= 0.0
        self.TagValueInputRangeMax = 100.0
        self.TagValueOutputRangeMin = 0.0
        self.TagValueOutputRangeMax = 100.0
        self.TagValueLowLimit = None
        self.TagValueLowLowLimit = None
        self.TagValueHighLimit = None
        self.TagValueHighHighLimit = None       
        self.TagDeltaValueLimitValue = None       
        self.TagValueLowLimitStatus = 0
        self.TagValueLowLowLimitStatus = 0
        self.TagValueHighLimitStatus = 0
        self.TagValueHighHighLimitStatus = 0
        pass

    def setTagValueRangeLow(self, value):
        self.TagValueRangeLow = value

    def setTagValueRangeHigh(self, value):
        self.TagValueRangeHigh = value
    
    def setTagValueLowLimit(self, value):
        self.TagValueLowLimit = value

    def setTagValueLowLowLimit(self, value):
        self.TagValueLowLowLimit = value

    def setTagValueHighLimit(self, value):
        self.TagValueHighLimit = value

    def setTagValueHighHighLimit(self, value):
        self.TagValueHighHighLimit = value

    def setTagDeltaValueLimit(self, value):
        self.TagDeltaValueLimitValue = value

    def setTagInputRange(self, RangeMin=0.0, RangeMax=100.0):
        self.TagValueInputRangeMin = RangeMin
        self.TagValueInputRangeMax = RangeMax
        pass

    def setTagOutputRange(self, RangeMin=0.0, RangeMax=100.0):
        self.TagValueOutputRangeMin = RangeMin
        self.TagValueOutputRangeMax = RangeMax        
        pass
    
    def checkTagValueRange(self, min=0.0, max=100.0):
        if not(min <= self.TagRawValue and self.TagRawValue <= max):
            print("The tag value out of range".upper())            

    def checkTagAlarm(self):
        self.TagValueLowLimitStatus = 0
        self.TagValueLowLowLimitStatus = 0
        self.TagValueHighLimitStatus = 0
        self.TagValueHighHighLimitStatus = 0        
        if self.TagValue <= self.TagValueLowLowLimit:
            self.TagValueLowLowLimitStatus = 1            
        if self.TagValueLowLowLimit < self.TagValue and self.TagValue <= self.TagValueLowLimit:
            self.TagValueLowLimitStatus = 1
        if self.TagValue >= self.TagValueHighLimit and self.TagValue < self.TagValueHighHighLimit:
            self.TagValueHighLimitStatus = 1
        if self.TagValue >= self.TagValueHighHighLimit:
            self.TagValueHighHighLimitStatus = 1
        pass

    def calTagRangeConvert(self):            
        self.checkTagValueRange(self.TagValueInputRangeMin, self.TagValueInputRangeMax)
        self.TagValue = ((self.TagValueOutputRangeMax - self.TagValueOutputRangeMin) / \
                             (self.TagValueInputRangeMax - self.TagValueInputRangeMin)) * (self.TagRawValue - self.TagValueInputRangeMin) \
                              + self.TagValueOutputRangeMin
        pass
 
class PIDIBaseInformation():
    def __init__(self) -> None:
        # ---- initial parameters ----
        self.IntegralTime = 800.0     # for 台塑
        self.DerivativeTime = 0.0        
        self.Proportiongain = 0.0
        self.IntegralGain = 0.0
        self.DerivativeGain = 0.0
        self.Error = 0.0
        self.IntegralError = 0.0
        self.LastOneError = 0.0
        self.LastTwoError = 0.0   
        self.PV_SS = 0.0
        self.MV_SS = 0.0
        self.Output = 0.0
        self.LastOneMV = 0.0
        self.dt = 1.0
        self.PIDGainType = PIDGAINTYPE.TIME
        self.PIDCalType = PIDCALTYPE.POSITION
        self.beta = 100.0    # 積分分離參數
        self.DeadBand = 1
        self.AWRMin = 1.0
        self.AWRMax = 99.0

        # class local 變數新增 20240227
        self.PV = 0.0
        self.PV_LastOne = 0.0
        self.PV_LastTwo = 0.0
        self.MV = 0.0
        self.MV_Delta = 0.0
        self.PIDMode = PIDMODE.PID
        self.ResetIntegralErrorFlag = 0
        pass
     
    def setProportiongGain(self, PB=None):
        if PB is None or PB == 0.0:
            self.Proportiongain = 0.0
        else:
            self.Proportiongain = 100 / PB    # 100 or 400 for 台塑
        pass

    def setIntegralGain(self, Ti=None):
        if Ti is None or Ti == 0.0:
            self.IntegralGain = 0.0
        else:
            self.IntegralGain = self.Proportiongain * (self.dt / Ti)

    def setDerivativeGain(self, Td):
        if Td is None or Td == 0.0:
            self.DerivativeGain = 0.0
        else:
            self.DerivativeGain = self.Proportiongain * (Td / self.dt)
        pass

    def setPVSteadyState(self, PV):
        self.PV_SS = PV

    def setMVSteadyState(self, MV):
        self.MV_SS = MV

    def setPIDGAINTYPE(self, PIDGainType):
        self.PIDGainType = PIDGainType

    def setPIDCALTYPE(self, PIDCalType):
        self.PIDCalType = PIDCalType

    def setLastOneError(self, LastOneError):
        self.LastOneError = LastOneError

    def setLastTwoError(self, LastTwoError):
        self.LastTwoError = LastTwoError

    def setLastOneMV(self, MV):
        self.LastOneMV = MV
        
    def setDeadBand(self, deadband):
        self.DeadBand = deadband

    def setPIDAWRMINMAX(self, min, max):
        self.AWRMin = min
        self.AWRMax = max
    
    ## ---- add by 20240227 ---- ##
    def setControlPeriod(self, dt=1):
        self.dt = dt


class PIDRegulation(PIDIBaseInformation):
    def __init__(self, PB=100.0, Ti=999999.0, Td=0.0, Kp=1.0, Ki=0.0, Kd=0.0, dt=1.0) -> None:
        super(PIDRegulation, self).__init__()
        self.dt = dt
        if self.PIDGainType == PIDGAINTYPE.TIME:
            self.setTime(PB, Ti, Td)  ## 20230322
        else:
            self.setGain(Kp, Ki, Kd)   ## 20230322
            pass

    def setTime(self, PB, Ti, Td):    ## 20230322
        self.setProportiongGain(PB)
        self.setIntegralGain(Ti)
        self.setDerivativeGain(Td)
        pass

    def setGain(self, Kp, Ki, Kd):      ## 20230322
        self.Proportiongain = Kp
        self.IntegralGain = Ki
        self.DerivativeGain = Kd
        
    def calError(self, SP, PV):
        return SP - PV
                
    def ResetIntegralError(self):
        self.IntegralError = 0.0

    def calPVFilter(self, PV, PV_Filter_LastOne, Ts=1, Tf=0):
        PV_Filter = PV_Filter_LastOne + (Ts / (Ts + Tf)) * (PV - PV_Filter_LastOne)
        return PV_Filter

    def calPIDPositionMV(self):       
        if self.PIDMode == PIDMODE.PID:         
            MV = self.Proportiongain * self.Error + \
                      self.IntegralGain * self.IntegralError +\
                      self.DerivativeGain * (self.PV - 2 * self.PV_LastOne + self.PV_LastTwo)
            pass
        elif self.PIDMode == PIDMODE.PI:
            MV = self.Proportiongain * self.Error + \
                      self.IntegralGain * self.IntegralError
            pass
        elif self.PIDMode == PIDMODE.PD:
            MV = self.Proportiongain * self.Error + \
                      self.DerivativeGain * (self.PV - 2 * self.PV_LastOne + self.PV_LastTwo)
            pass
        elif self.PIDMode == PIDMODE.P:
            MV = self.Proportiongain * self.Error
            pass

        Output = self.MV_SS + MV  
        DeltaMV = Output - self.LastOneMV
        DeltaMV = self.checkDeltaMV(DeltaMV, DeltaMVMin=-self.MV_Delta, DeltaMVMax=self.MV_Delta)
        self.Output = self.LastOneMV + DeltaMV    
        return self.Output
    
    def calPIDVelocityMV(self):             
        if self.PIDMode == PIDMODE.PID:
            DeltaMV = self.Proportiongain * (self.Error - self.LastOneError) +\
                      self.IntegralGain * (self.Error) +\
                      self.DerivativeGain * (self.PV - 2 * self.PV_LastOne + self.PV_LastTwo)
            pass
        elif self.PIDMode == PIDMODE.PI:
            DeltaMV = self.Proportiongain * (self.Error - self.LastOneError) +\
                      self.IntegralGain * (self.Error)
            pass
        elif self.PIDMode == PIDMODE.PD:
            DeltaMV = self.Proportiongain * (self.Error - self.LastOneError) +\
                      self.DerivativeGain * (self.PV - 2 * self.PV_LastOne + self.PV_LastTwo)
            pass
        elif self.PIDMode == PIDMODE.P:
            DeltaMV = self.Proportiongain * (self.Error - self.LastOneError)
            pass
        
        DeltaMV = self.checkDeltaMV(DeltaMV, DeltaMVMin=-self.MV_Delta, DeltaMVMax=self.MV_Delta)
        self.Output = self.LastOneMV + DeltaMV        
        return self.Output

    def checkError(self, Error):
        if abs(Error) > self.beta:
            return 0
        else:
            return Error

    def checkMV(self, mv, min, max):
        if mv > max:
            mv = max
        elif mv < min:
            mv = min
        return mv

    def checkDeltaMV(self, DeltaMV, DeltaMVMin=-100, DeltaMVMax=100):
        if DeltaMV > DeltaMVMax:
            DeltaMV = DeltaMVMax
        elif DeltaMV < DeltaMVMin:
            DeltaMV = DeltaMVMin        
        return DeltaMV

    def updateParameters(self):
        self.LastTwoError = self.LastOneError
        self.LastOneError = self.Error
        self.LastOneMV = self.Output


    def calRangeConvert(self, Value, InputRangeMin, InputRangeMax, OutputRangeMin, OutputRangeMax):            
        value = ((OutputRangeMax - OutputRangeMin) / (InputRangeMax - InputRangeMin)) * \
                (Value - InputRangeMin) + OutputRangeMin
        return value

    def Reset_PID(self):
        self.Error = 0
        self.LastOneError = 0
        self.LastTwoError = 0
        self.IntegralError = 0