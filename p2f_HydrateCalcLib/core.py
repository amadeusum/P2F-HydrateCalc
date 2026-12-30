import math
import pandas as pd
import numpy as np
import scipy
import os
import functools

R = 8.31446261815324 #m^3 Pa/mol K
boltzmannConstant = 1.380649E-23 #m^2 kg/s^2 K
N_A = 6.02214076E23 #mol^-1

fluidData = pd.read_csv(os.path.join(os.path.dirname(__file__),'componentData.csv'), encoding='utf-8-sig').to_numpy()
interactionParameters = pd.read_csv(os.path.join(os.path.dirname(__file__),'interactionParameters.csv'), encoding='utf-8-sig').to_numpy()
saltData = pd.read_csv(os.path.join(os.path.dirname(__file__),'Salt Data.csv'), encoding='utf-8-sig').to_numpy()
inhibitorData = pd.read_csv(os.path.join(os.path.dirname(__file__),'Organic Inhibitor Data.csv'), encoding='utf-8-sig').to_numpy()

#Obtain component data for given components present in the simulated system
def getComponentData(componentList):
    mask = np.isin(fluidData[:, 0], componentList)
    componentData = fluidData[mask]
    
    return componentData

def getInteractionParameters(componentList):
    compounds = np.nonzero(componentList)
    
    if len(compounds[0]) > 1:
        mixConstants = np.zeros((len(compounds[0]),len(compounds[0])))
        for i in range(len(compounds[0])):
            for j in range(len(compounds[0])):
                mixConstants[i][j] = interactionParameters[componentList[i]][componentList[j]+1]
    else:
        mixConstants = [[0]]
    
    return mixConstants

#Generate a pressure guess (in Pa) from input temperature and component mole fractions
def guessPressure(componentData, moleFractions, T):
    if T < 273.15:
        guessPressure = 1
        for i in range(len(moleFractions)):
            guessPressure *= moleFractions[i]*componentData[i][14]*math.exp(componentData[i][15]*T)
        
        return guessPressure**(1/len(moleFractions))
    else:
        guessPressure = 1
        for i in range(len(moleFractions)):
            guessPressure *= moleFractions[i]*componentData[i][16]*math.exp(componentData[i][17]*T)

        return guessPressure**(1/len(moleFractions))

#Generate a temperature guess (in K) from input pressure and component mole fractions
#ln(P) of guessPressure is linear in T on each side of 273.15 K, so it is bracketed rather than solved with fsolve, which
#overflowed at high pressure. Where the correlation gives no answer (e.g. pure C5H12), the nearest limit is returned.
def guessTemperature(compounds, moleFractions, P):
    def pressureMatch(guessT):
        return guessPressure(compounds, moleFractions, guessT) - P
    
    low, high = 200., 320.
    if pressureMatch(low) >= 0:
        return low
    if pressureMatch(high) <= 0:
        return high
    return scipy.optimize.brentq(pressureMatch, low, high)

#Peng-Robinson-Stryjek-Vera Equation of State
#D. Y. Peng, D. B. Robinson, A new two-constant equation of state, Industrial & Engineering Chemistry Fundamentals (1976). doi:https://doi.org/10.1021/i160057a011.
#R. Stryjek, J. H. Vera, Prsv: An improved peng—robinson equation of state for pure compounds and mixtures, The Canadian Journal of Chemical Engineering (1986). doi:https://doi.org/10.1002/cjce.5450640224.
def PRSV(compoundData, moleFractions, T, P, interactionParameters):
    noComponents = len(moleFractions)
    #Calculate "b" value for each pure substance and add to weighted and unweighted lists
    bmix = 0
    b = [0]*noComponents
    for i in range(noComponents):    
        Tc = compoundData[i][2]
        Pc = compoundData[i][3]*1E6
        b[i] = 0.07780*(R*Tc/Pc)
        bmix += b[i]*moleFractions[i]
        
    #Calculate the "a" values for all pure compounds
    a = [0]*noComponents
    for i in range(noComponents):
        Tc = compoundData[i][2]
        Pc = compoundData[i][3]*1E6
        omega = compoundData[i][4]
        kappa1 = compoundData[i][5]
        kappa = 0.378893 + 1.4897153*omega - 0.17131848*omega**2 + 0.0196554*omega**3 + kappa1*(1+math.sqrt(T/Tc))*(0.7-(T/Tc))
        alpha = (1 + kappa*(1-math.sqrt(T/Tc)))**2
        a[i] = 0.45724*((R**2)*(Tc**2)/Pc)*alpha
        
    #Finally, determine the partial "a" values based on mole ratios
    amix = 0
    xia = np.zeros(noComponents)
    for i in range(noComponents):
        for j in range(noComponents):
            amix += (math.sqrt(a[i]*a[j]))*(1-interactionParameters[i][j])*moleFractions[i]*moleFractions[j]
            xia[i] += (math.sqrt(a[i]*a[j]))*(1-interactionParameters[i][j])*moleFractions[j]
            
    A = float(amix*P/((R*T)**2))
    B = float((bmix*P)/(R*T))
    
    Z = np.roots([1, -1+B, A-3*(B**2)-2*B, -1*A*B+B**2+B**3])
    
    #Analyze roots: keep the physically meaningful real roots (Z > B). A tolerance on the imaginary part is
    #needed because np.roots can return a real root with a tiny imaginary part, which np.iscomplex rejected,
    #leaving ZVmix undefined.
    realZ = [z.real for z in Z if abs(z.imag) <= 1E-8*max(1, abs(z.real)) and z.real > B]
    if len(realZ) == 0:
        raise ValueError("PRSV: no physical compressibility factor root found")
    ZVmix = max(realZ)
    ZLmix = min(realZ)

    #Stable root: where three roots exist, the one with the lower Gibbs energy (lower mixture fugacity
    #coefficient). Previously the largest (vapor) root was always used, so above the vapor pressure of the
    #guest (e.g. C3H8 above 0.56 MPa at 279 K) the fugacity of a metastable vapor was used instead of the liquid's.
    def lnPhiMix(z):
        return z-1-math.log(z-B)-(A/(2*math.sqrt(2)*B))*math.log((z+(1+math.sqrt(2))*B)/(z+(1-math.sqrt(2))*B))
    Zmix = min((ZVmix, ZLmix), key=lnPhiMix)
    
    #Calculate molar volumes for each compound
    VmVap = (ZVmix*R*T/P)
    VmLiq = (ZLmix*R*T/P)
    
    fugVap = np.zeros(noComponents)
    
    #Calculate fugacities for each of the compounds (in the stable phase)
    for i in range(noComponents):
        fugVap[i] = P*moleFractions[i]*math.exp((b[i]/bmix)*(Zmix-1)-math.log(Zmix-B)-(A/(2*math.sqrt(2)*B))*(2*xia[i]/amix-b[i]/bmix)*math.log((Zmix+(1+math.sqrt(2))*B)/(Zmix+(1-math.sqrt(2))*B)))
       
    #Returns the vapor and liquid root molar volumes (equal when there is one root), the fugacities and the
    #compressibility factor of the stable root
    return VmVap, VmLiq, fugVap, Zmix

#Vapor pressure (Pa) of a pure component from PRSV, by equal fugacity of the liquid and vapor roots; None at or above Tc.
@functools.lru_cache(maxsize=4096)
def PRSVvaporPressure(componentID, T):
    row = fluidData[fluidData[:, 0] == componentID][0]
    Tc, Pc = row[2], row[3]*1E6
    if T >= Tc:
        return None
    def lnPhiDiff(lnP):
        P = math.exp(lnP)
        VmVap, VmLiq, _, _ = PRSV([row], [1.0], T, P, [[0]])
        ZV, ZL = P*VmVap/(R*T), P*VmLiq/(R*T)
        b = 0.07780*R*Tc/Pc; B = b*P/(R*T)
        omega, kappa1 = row[4], row[5]
        kappa = 0.378893 + 1.4897153*omega - 0.17131848*omega**2 + 0.0196554*omega**3 + kappa1*(1+math.sqrt(T/Tc))*(0.7-(T/Tc))
        A = 0.45724*((R**2)*(Tc**2)/Pc)*(1 + kappa*(1-math.sqrt(T/Tc)))**2*P/((R*T)**2)
        lnPhi = lambda z: z-1-math.log(z-B)-(A/(2*math.sqrt(2)*B))*math.log((z+(1+math.sqrt(2))*B)/(z+(1-math.sqrt(2))*B))
        return lnPhi(ZL) - lnPhi(ZV), ZV - ZL
    #Find the pressure range with three roots, then solve for equal fugacities inside it
    for n in (100, 1000):
        lnPs = np.linspace(math.log(10.0), math.log(Pc), n)
        three = [lnP for lnP in lnPs if lnPhiDiff(lnP)[1] > 1E-9]
        if len(three) >= 2 and lnPhiDiff(three[0])[0]*lnPhiDiff(three[-1])[0] < 0:
            return math.exp(scipy.optimize.brentq(lambda x: lnPhiDiff(x)[0], three[0], three[-1], xtol=1E-12))
    return None

#Phase of the guest (hydrate former) phase at T, P: "V" (vapor or supercritical) or "L" (liquid).
#Pure guest: liquid below Tc and above its PRSV vapor pressure. Mixture: liquid only below the pseudocritical
#temperature (Kay's rule) and where the stable PRSV root is liquid-like (the smaller of three roots, or a single
#root with molar volume below 1.75 b); dew/bubble points of mixtures are not computed.
def guestPhase(compoundData, moleFractions, T, P, interactionParameters):
    if len(moleFractions) == 1:
        Psat = PRSVvaporPressure(int(compoundData[0][0]), float(T))
        return "L" if Psat is not None and P > Psat else "V"
    Tpc = sum(x*row[2] for x, row in zip(moleFractions, compoundData))
    if T >= Tpc:
        return "V"
    VmVap, VmLiq, _, Zmix = PRSV(compoundData, moleFractions, T, P, interactionParameters)
    Vm = Zmix*R*T/P
    if VmVap != VmLiq:
        return "L" if abs(Vm - VmLiq) < abs(Vm - VmVap) else "V"
    bmix = sum(x*0.07780*R*row[2]/(row[3]*1E6) for x, row in zip(moleFractions, compoundData))
    return "L" if Vm/bmix < 1.75 else "V"

#Calculates the hydration number of a hydrate at equilibrium
def hydrationNumber(structure, occupancies):
    if sum(occupancies[0] + occupancies[1]) != 0:
        if structure == "I":
            hydrationNumber = 46/(sum(occupancies[0])*2+sum(occupancies[1])*6)
        else:
            hydrationNumber = 136/(sum(occupancies[0])*16+sum(occupancies[1])*8)
        
        return hydrationNumber
    else:
        return None
    
#Calculates the density of the equilibrium hydrate structure (in kg/m^3)
def hydrateDensity(structure, occupancies, compoundData, moleFractions, T, P):
    noCompounds = len(moleFractions)
    guestMass = 0
    
    molarmass = np.zeros(noCompounds)
    for i in range(noCompounds):
        molarmass[i] = compoundData[i][9]/1000
    
    if structure == "I":
        Vm_water = (11.835+2.217E-5*T+2.242E-6*T**2)**3*(1E-30*N_A/46)-8.006E-9*P/1E6+5.448E-12*(P/1E6)**2 #m3/mol
        waterMass = 18.02/1000/Vm_water #kg/m3
        for i in range(noCompounds):
            guestMass += (molarmass[i]*occupancies[0][i]*2 + molarmass[i]*occupancies[1][i]*6)/Vm_water/46
    elif structure == "II":
        Vm_water = (17.13+2.249E-4*T+2.013E-6*T**2-1.009E-9*T**3)**3*(1E-30*N_A/136)-8.006E-9*P/1E6+5.448E-12*(P/1E6)**2 #m3/mol
        waterMass = 18.02/1000/Vm_water #kg/m3
        for i in range(noCompounds):
            guestMass += (molarmass[i]*occupancies[0][i]*16 + molarmass[i]*occupancies[1][i]*8)/Vm_water/136
            
    return waterMass + guestMass, guestMass

#Hu-Lee-Sum Inhibition Model
#Y. Hu, B. R. Lee, A. K. Sum, AIChE J. 63 (2017) 5111; 64 (2018) 2240; Y. Hu, J.-H. Sa, B. R. Lee, A. K. Sum, AIChE J. 64 (2018) 4097.
#saltConcs: wt% of each salt based on water (g salt per 100 g of salt + water), in the row order of Salt Data.csv;
#a shorter list covers the first rows only. inhibitorConcs: wt% of each organic inhibitor based on the salt
#solution, in the row order of Organic Inhibitor Data.csv.
M_WATER = 18.01528 #g/mol

#ZnCl2 and ZnBr2 concentrations are converted to effective concentrations with the fitted polynomials of the HLS workbook
saltConversions = {
    "ZnCl2": lambda w: -7.9293E-5*w**3 + 0.0081614*w**2 + 0.56761*w,
    "ZnBr2": lambda w: -5.5266E-4*w**3 + 0.037216*w**2 + 0.2608*w,
}

def effectiveSaltConcs(saltConcs):
    return [saltConversions[saltData[i][0]](w) if saltData[i][0] in saltConversions else w for i, w in enumerate(saltConcs)]

#Applied at all temperatures, as in the HLS Correlation app (previously None below freezingPoint).
#freezingPoint is kept for compatibility and is not used.
def HuLeeSum(T, saltConcs, inhibitorConcs, betaGas, freezingPoint=None):
    saltConcs = effectiveSaltConcs(saltConcs)
    noSalts = len(saltConcs)
    noInhibitors = len(inhibitorConcs)
    if sum(saltConcs) != 0:
        catMols = np.zeros(noSalts)
        anMols = np.zeros(noSalts)
        catMolFracs = np.zeros(noSalts)
        anMolFracs = np.zeros(noSalts)

        #Calculate mole fractions for the anions and cations in solution
        for i in range(noSalts):
            catMols[i] = saltConcs[i]/saltData[i][1]*saltData[i][4]
            anMols[i] = saltConcs[i]/saltData[i][1]*saltData[i][5]
        totalSaltMols = sum(catMols)+sum(anMols)
        waterMols = (100-sum(saltConcs))/M_WATER
        for i in range(noSalts):
            catMolFracs[i] = saltData[i][2]*catMols[i]/(waterMols+totalSaltMols)
            anMolFracs[i] = saltData[i][3]*anMols[i]/(waterMols+totalSaltMols)

        totalEffSaltMols = sum(catMolFracs) + sum(anMolFracs)
    else:
        waterMols = 100/M_WATER
        totalSaltMols = 0
        totalEffSaltMols = 0

    #Calculate mole fractions for the organic inhibitors in solution
    inhibitorMols = np.zeros(noInhibitors)
    inhibitorMolFracs = np.zeros(noInhibitors)
    for i in range(noInhibitors):
        inhibitorMols[i] = inhibitorConcs[i]/(1-0.01*inhibitorConcs[i])/inhibitorData[i][1]
    totalMols = totalSaltMols + sum(inhibitorMols)
    for i in range(noInhibitors):
        inhibitorMolFracs[i] = inhibitorMols[i]/(totalMols+waterMols)

    #Calculate the activity of the salt ions and organic inhibitors in solution
    lnawSalts = -1.06152*totalEffSaltMols+3.25726*totalEffSaltMols*totalEffSaltMols-37.2263*totalEffSaltMols*totalEffSaltMols*totalEffSaltMols
    lnawInhibitors = np.zeros(noInhibitors)
    for i in range(noInhibitors):
        lnawInhibitors[i] = inhibitorData[i][2]*inhibitorMolFracs[i]+inhibitorData[i][3]*inhibitorMolFracs[i]**2

    Tinhibited = T/(1-betaGas*(lnawSalts+sum(lnawInhibitors))*T)
    return Tinhibited

#Typical beta_gas values (1/K) of the HLS correlation for structure I and II hydrates
typicalBetaGas = {"I": 0.00091196, "II": 0.0008755}

#beta_gas for the HLS correlation: the typical value for the hydrate structure ("I" or "II"), or a custom value if given
def betaGas(structure, custom=None):
    if custom is not None:
        if not custom > 0:
            raise ValueError("A custom beta_gas must be positive")
        return float(custom)
    if structure not in typicalBetaGas:
        raise ValueError(f"No typical beta_gas for structure {structure!r}; give a custom value")
    return typicalBetaGas[structure]
