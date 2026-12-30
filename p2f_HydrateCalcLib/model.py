from . import core
import math
import scipy
import numpy
from thermo.unifac import UNIFAC, PSRKSG, PSRKIP
import ast
import pandas as pd
import os

R = 8.31446261815324 #m^3 Pa/mol K = J/mol K
boltzmannConstant = 1.380649E-23 #m^2 kg/s^2 K
N_A = 6.02214076E23 #mol^-1
errorMargin = 1E-5 #Relative convergence tolerance of the cage occupancy iteration
maxOccupancyIterations = 500 #Stops a non-converging occupancy iteration instead of hanging
residualTolerance = 1E-4 #|ln(f_h/f_w)| accepted as equilibrium (about 0.01% in fugacity)

langParameters = pd.read_csv(os.path.join(os.path.dirname(__file__),'KlaudaSandlerLangParams.csv'), encoding='utf-8-sig').to_numpy()
PvapConsts = pd.read_csv(os.path.join(os.path.dirname(__file__),'KlaudaSandlerP_vap.csv'), encoding='utf-8-sig').to_numpy()

hydrateCellProperties = pd.read_csv(os.path.join(os.path.dirname(__file__),'hydrateCellProperties.csv'), encoding='utf-8-sig').to_numpy()
def getHydrateCellProperties(structure):
    mask = hydrateCellProperties[:, 0] == structure
    cellProperties = hydrateCellProperties[mask]
    return cellProperties

def henrysLawConst(compoundData, T):
    constants = compoundData[10:14]
    H_i = 101325*math.exp(-1*(constants[0] + constants[1]/T + constants[2]*math.log(T) + constants[3]*T))
    return H_i 

def Z(compoundData, T, P):
    noComponents = len(compoundData)
    Z = numpy.zeros(noComponents)
    waterData = numpy.array([0, "H2O", 647.3, 22.09, 0.3438, -0.06635, {16: 1}, None, None, 18.02, None, None, None, None, 0, 0, 0,	0])
    for i in range(noComponents):
        localCompoundData = compoundData[i]
        localCompoundData = numpy.column_stack((localCompoundData, waterData))
        localCompoundData = localCompoundData.transpose()
        #Liquid-root compressibility of the water-rich mixture (Poynting correction for the dissolved gas).
        #Previously the largest (vapor-like) root was used, which jumps to the liquid root once the vapor root
        #disappears (about 1.4 MPa for CO2), leaving a discontinuity in the equilibrium residual. It was also
        #evaluated at 273.15 K regardless of T.
        VmLiq = core.PRSV(localCompoundData, [0.00001, 0.99999], T, P, [[0,0],[0,0]])[1]
        Z[i] = P*VmLiq/(R*T)
    return Z

def liqPhaseComposition(compounds, T, fug_vap, compoundData, P):
    noComponents = len(compounds)
    x = numpy.zeros(noComponents+1)
    Z_inf = Z(compoundData, T, P) #computed once instead of once per component
    for i in range(noComponents):
        x[i+1] = fug_vap[i]/(henrysLawConst(compoundData[i], T)*math.exp(Z_inf[i]))
    x[0] = 1-sum(x) #Water composition
    return x

def activityCoeff(T, phaseComposition, chemGroups):
    chemGroupList = [{16: 1}]
    for i in range(len(chemGroups)):
        chemGroupList.append(ast.literal_eval(chemGroups[i]))

    GE = UNIFAC.from_subgroups(T, phaseComposition, chemGroupList, interaction_data=PSRKIP, subgroups=PSRKSG).gammas()[0]
    return GE

def freezingPointDepression(compounds, T, fug_vap, compoundData, P, chemGroups):
    phaseComposition = liqPhaseComposition(compounds, T, fug_vap, compoundData, P)
    deltadT = R*(273.15)**2/6011*math.log(phaseComposition[0]*activityCoeff(T, phaseComposition, chemGroups))
    return deltadT

def deltaHydratePotential(T, structure, vaporFugacities, compoundData, compounds, Ac, Bc, Dc):
    cellProperties = getHydrateCellProperties(structure) 
    fractions = 0
    Deltamu_H_w = 0

    #Calculates the fractional occupancy of small and large shells by each component
    def frac(T, vaporFugacities, compoundData, structure, compounds, Ac, Bc, Dc):
        def Lang_Const(T, Ac, Bc, Dc):    
            Cml = math.exp(Ac + Bc/T + Dc/T/T)
            
            return Cml

        def Lang_GG_Const(T, compoundData, fracs, structure):
            try:
                I = compoundData[:,7]#eV
                alpha = compoundData[:,8]#angstrom^3
            except:
                I = [compoundData[0][7]]
                alpha = [compoundData[0][8]]
                
            noComponents = len(I)    
                
            Cgg = [[1,1] for i in range(noComponents)]
            
            C6 = numpy.zeros((noComponents,noComponents))
            C8 = numpy.zeros((noComponents,noComponents))
            C10 = numpy.zeros((noComponents,noComponents))
                    
            #Dispersion Coefficients for each guest-guest interaction
            for i in range(noComponents):
                for j in range(noComponents):
                    C6[i][j] = (3/2)*alpha[i]*alpha[j]*I[i]*I[j]/(I[i]+I[j])*23.05/.001987
                    C8[i][j] = 496778.3824*alpha[i]*alpha[j]*(I[i]/(2*I[i]+I[j])+I[j]/(2*I[j]+I[i]))
                    C10[i][j] = 13260598.42*alpha[i]*alpha[j]/(I[i]+I[j])
            
            wrgg = [[[[0,0],[0,0]] for i in range(noComponents)] for i in range(noComponents)]
            
            #Unsure exactly what these are relative to r, just dont touch it if you want to stay sane.
            if structure == "I":
                a_lc = 12.03
                for i in range(noComponents):
                    for j in range(noComponents):
                        r0 = a_lc*0.86602
                        wrgg[i][j][0][0] = -1*C6[i][j]*12.25367/(r0**6)-C8[i][j]*10.3552/(r0**8)-C10[i][j]*9.5644/(r0**10)
                        r1 = a_lc*0.55901
                        wrgg[i][j][0][1] = -1*C6[i][j]*13.41525/(r1**6)-C8[i][j]*12.38994/(r1**8)-C10[i][j]*12.12665/(r1**10)
                        
                        r0 = a_lc*0.55901
                        wrgg[i][j][1][0] = -1*C6[i][j]*4.47175/(r0**6)-C8[i][j]*4.12998/(r0**8)-C10[i][j]*4.02482/(r0**10)
                        r1 = a_lc*0.5
                        wrgg[i][j][1][1] = -1*C6[i][j]*5.14048/(r1**6)-C8[i][j]*3.74916/(r1**8)-C10[i][j]*3.09581/(r1**10)
            elif structure == "II":
                a_lc = 17.31
                for i in range(noComponents):
                    for j in range(noComponents):
                        r0 = a_lc*0.35355
                        wrgg[i][j][0][0] = -1*C6[i][j]*6.92768/(r0**6)-C8[i][j]*6.23392/(r0**8)-C10[i][j]*6.06724/(r0**10)
                        r1 = a_lc*0.41457
                        wrgg[i][j][0][1] = -1*C6[i][j]*6.91143/(r1**6)-C8[i][j]*6.28271/(r1**8)-C10[i][j]*6.10214/(r1**10)
                        
                        r0 = a_lc*0.41457
                        wrgg[i][j][1][0] = -1*C6[i][j]*13.82287/(r0**6)-C8[i][j]*12.56542/(r0**8)-C10[i][j]*12.20428/(r0**10)
                        r1 = a_lc*0.43301
                        wrgg[i][j][1][1] = -1*C6[i][j]*5.11677/(r1**6)-C8[i][j]*4.33181/(r1**8)-C10[i][j]*4.11102/(r1**10)
            
            #Obtain the interaction energy of guests
            for i in range(noComponents):
                for j in range(noComponents):
                    for k in range(2):
                        Cgg[i][k] *= math.exp(-1*(wrgg[i][j][k][0]*fracs[0][j])/T)*math.exp(-1*(wrgg[i][j][k][1]*fracs[1][j])/T)
            
            return Cgg
        
        noComponents = len(vaporFugacities)

        guessFractions = numpy.zeros((2, noComponents))
        oldGuessFractions = [[1 for i in range(noComponents)],[1 for i in range(noComponents)]]
        Cgg = [[1.5, 1.5] for i in range(noComponents)]
        langConsts = [[0, 0] for i in range(noComponents)]
        fracDiff = [[1 for i in range(noComponents)],[1 for i in range(noComponents)]]

        if structure == "I":
            structureIndex = 0
        else:
            structureIndex = 1
        
        #Iterate over shell occupancy until the average fractional occupancy of all shells does not change by a factor greater than the error margin
        iterations = 0
        while abs(sum(fracDiff[0])/noComponents+sum(fracDiff[1])/noComponents)/2 >= errorMargin: #average fractional occupancy difference of all shells
            iterations += 1
            if iterations > maxOccupancyIterations:
                raise RuntimeError("Cage occupancy iteration did not converge")
            fracDiff = numpy.zeros((2, noComponents))
            for i in range(2):
                denominator = 0
                
                for j in range(noComponents):
                    langConsts[j][i] = Lang_Const(T, Ac[structureIndex][i][j], Bc[structureIndex][i][j], Dc[structureIndex][i][j])*math.sqrt(1-fracDiff[i][j])
                    denominator += Cgg[j][i]*langConsts[j][i]*vaporFugacities[j]        
                
                #Determine the difference in fractional occupancy between the previous guess fraction and the new guess fraction for each component
                for j in range(noComponents):
                    guessFractions[i][j] = Cgg[j][i]*langConsts[j][i]*vaporFugacities[j]/(1 + denominator)
                    fracDiff[i][j] = abs(guessFractions[i][j]/oldGuessFractions[i][j]-1)/noComponents
                    oldGuessFractions[i][j]=guessFractions[i][j]
                
            #Guess a new guest-weighted Langmuir constant with new guess Fractions
            Cgg = Lang_GG_Const(T, compoundData, guessFractions, structure)

        for i in range(2):
            for j in range(noComponents):
                if guessFractions[i][j] < 1E-10:
                    guessFractions[i][j] = 0
            
        return guessFractions

    fractions = frac(T, vaporFugacities, compoundData, structure, compounds, Ac, Bc, Dc)
    
    Deltamu_H_w += R*T*cellProperties[0][10]*math.log(1-sum(fractions[0]))
    Deltamu_H_w += R*T*cellProperties[1][10]*math.log(1-sum(fractions[1]))
    return Deltamu_H_w, fractions

def waterFugacity(T, P, phase, fug_vap, compounds, compoundData):
    if phase == "ice":
        Vm_water = 1.912E-5 + T*8.387E-10 + (T**2)*4.016E-12
        Psat_water = math.exp(4.6056*math.log(T)-5501.1243/T+2.9446-T*8.1431E-3)
        f_w = Psat_water*math.exp(Vm_water*(P-Psat_water)/(R*T))
    elif phase == "liquid":
        chemGroups = compoundData[:,6]
        Vm_water = math.exp(-10.921 + 2.5E-4*(T-273.15) - 3.532E-4*(P/1E6-0.101325) + 1.559E-7*((P/1E6-.101325)**2))
        Psat_water = math.exp(4.1539*math.log(T)-5500.9332/T+7.6537-16.1277E-3*T)
        phaseComposition = liqPhaseComposition(compounds, T, fug_vap, compoundData, P)
        f_w = phaseComposition[0]*activityCoeff(T, phaseComposition, chemGroups)*Psat_water*math.exp(Vm_water*(P-Psat_water)/(R*T))
    return f_w

#Equation A2 in Sandler (2000)
def hydrateFugacity(T, P, PvapConsts, structure, fug_vap, compounds, compoundData, Ac, Bc, Dc):
    noComponents = len(compounds)
    cellProperties = getHydrateCellProperties(structure)

    #Molar volume of water (m^3/mol)
    if structure == "I":
        Vm_water = (11.835+2.217E-5*T+2.242E-6*T**2)**3*(1E-30*N_A/46)-8.006E-9*P/1E6+5.448E-12*(P/1E6)**2
    elif structure == "II":
        Vm_water = (17.13+2.249E-4*T+2.013E-6*T**2-1.009E-9*T**3)**3*(1E-30*N_A/136)-8.006E-9*P/1E6+5.448E-12*(P/1E6)**2
    
    dH = deltaHydratePotential(T, structure, fug_vap, compoundData, compounds, Ac, Bc, Dc)
    frac = dH[1]
    
    A = 0
    B = 0
    D = 0
    
    denominator = 0
    for i in range(noComponents):
        denominator += frac[0][i]*cellProperties[0][10]
        denominator += frac[1][i]*cellProperties[1][10]
            
    Z = numpy.zeros(noComponents)
    for i in range(noComponents):
        for j in range(2):
            if denominator != 0:
                Z[i] += (frac[j][i]*cellProperties[j][10])/denominator
            else:
                Z[i] = 0
            
    #PvapConsts is aligned row-for-row with compoundData (see KlaudaSandler2003._vaporPressureConstants);
    #a guest without constants for this structure is NaN and may only appear with zero occupancy.
    for i in range(noComponents):
        if Z[i] == 0:
            continue
        if numpy.isnan(PvapConsts[i,3]):
            raise ValueError(f"No structure {structure} vapor pressure constants for guest {compoundData[i][1]}")
        A += PvapConsts[i,3]*Z[i]
        B += PvapConsts[i,4]*Z[i]
        D += PvapConsts[i,6]*Z[i]
    
    Psat_water = math.exp(A*math.log(T)+B/T+2.7789+D*T)
    
    f_h = Psat_water*math.exp(Vm_water*(P-Psat_water)/(R*T))*math.exp(dH[0]/R/T)
    return f_h,frac

#J. B. Klauda, S. I. Sandler, Phase behavior of clathrate hydrates:
#a model for single and multiple gas component hydrates, Chem-
#ical Engineering Science (2003). doi:https://doi.org/10.1016/
#S0009-2509(02)00435-9.
class KlaudaSandler2003:
    """Hydrate equilibrium (L-H-V or I-H-V) for a gas mixture.

    componentList and moleFractions may be given in any order; mole fractions are normalised to 1 and
    components with zero mole fraction are ignored. Results that are per component (eqFrac and the
    per-structure fractions in structureResults) follow the order of the componentList that was passed in.

    eqPhase is "L-H-V", "I-H-V", "L-H-L" or "I-H-L": water (liquid or ice), hydrate, and the guest phase (vapor or
    liquid; see core.guestPhase).

    Results when no hydrate structure could be solved: eqStructure is None, eqFrac is all zeros, and
    pressure is inf (definedVariable "T") or temperature is nan (definedVariable "P").
    """
    @property
    def eqPhase(self):
        #Water phase (L = liquid water, I = ice), hydrate, guest phase (V = vapor, L = liquid guest)
        return ("I" if self.waterPhase == "ice" else "L") + "-H-" + self.guestPhase

    def __init__(self, componentList, moleFractions, definedVariable = "T", temperature = None, pressure = None):
        componentList = [int(c) for c in componentList]
        moleFractions = [float(x) for x in moleFractions]
        if len(componentList) != len(moleFractions):
            raise ValueError("componentList and moleFractions must have the same length")
        if len(set(componentList)) != len(componentList):
            raise ValueError("componentList contains a component more than once")
        unknown = [c for c in componentList if c not in core.fluidData[:, 0] or c == 0]
        if unknown:
            raise ValueError(f"Unknown component ID(s): {unknown}")
        if any(x < 0 for x in moleFractions) or sum(moleFractions) <= 0:
            raise ValueError("Mole fractions must be non-negative and sum to more than zero")

        total = sum(moleFractions)
        self.componentList = componentList
        self.moleFractions = [x/total for x in moleFractions]

        #Internally, components are held in ascending ID order: getComponentData returns rows in the order of
        #componentData.csv, so the mole fractions and interaction parameters must follow that order too.
        #(Previously, input given out of order paired mole fractions with the wrong components.)
        present = [i for i in range(len(componentList)) if self.moleFractions[i] > 0]
        self._inputIndex = sorted(present, key=lambda i: componentList[i])
        self._ids = [componentList[i] for i in self._inputIndex]
        self._x = [self.moleFractions[i] for i in self._inputIndex]

        self.componentData = core.getComponentData(self._ids)
        self.interactionParameters = core.getInteractionParameters(self._ids)
        self.definedVariable = definedVariable

        if temperature != None and definedVariable == "T":
            self.temperature = temperature
            if pressure != None:
                self.pressure = pressure
            else:
                self.pressure = core.guessPressure(self.componentData, self._x, self.temperature)

        elif pressure != None and definedVariable == "P":
            self.pressure = pressure
            if temperature != None:
                self.temperature = temperature
            else:
                self.temperature = core.guessTemperature(self.componentData, self._x, self.pressure)

        else:
            raise Exception("Chosen defined variable is not defined")

        self.simResults = self.simulation()

    #Langmuir parameters for each compound, shape (2, 2, n) indexed [structureIndex][shell][compound] as frac() expects.
    #Guests without parameters get Ac = -100 (non-enclathrating), for sII as well as sI.
    def _langmuirParameters(self, structure):
        noCompounds = len(self._ids)
        Ac = numpy.full((2,2,noCompounds), -100.0)
        Bc = numpy.zeros((2,2,noCompounds))
        Dc = numpy.zeros((2,2,noCompounds))
        for j in range(2):
            for k, compound in enumerate(self._ids):
                rows = numpy.where((langParameters[:,0] == structure) & (langParameters[:,1] == j) & (langParameters[:,2] == compound))[0]
                if len(rows) > 0:
                    Ac[:,j,k] = langParameters[rows[0], 3]
                    Bc[:,j,k] = langParameters[rows[0], 4]
                    Dc[:,j,k] = langParameters[rows[0], 5]
        return Ac, Bc, Dc

    #Hydrate vapor pressure constants, one row per compound in the same order as componentData (NaN where the
    #table has no row for that guest and structure). Previously, when the table had a single row for the
    #guests, the whole table was used and row 0 (sI CH4) was read for any guest.
    def _vaporPressureConstants(self, structure):
        consts = numpy.full((len(self._ids), PvapConsts.shape[1]), numpy.nan)
        for k, compound in enumerate(self._ids):
            rows = numpy.where((PvapConsts[:,0] == structure) & (PvapConsts[:,1] == compound))[0]
            if len(rows) > 0:
                consts[k, 3:] = PvapConsts[rows[0], 3:].astype(float)
        return consts

    #Solve one hydrate structure for the undefined variable. Returns (value, fractions, message); value is None on failure.
    def _solveStructure(self, structure, waterPhase):
        noCompounds = len(self._ids)
        noFrac = numpy.zeros((2, noCompounds))
        Ac, Bc, Dc = self._langmuirParameters(structure)
        localPvapConsts = self._vaporPressureConstants(structure)

        #A structure can only form if at least one guest has Langmuir parameters and vapor pressure constants for it
        formers = [k for k in range(noCompounds) if (Ac[0,:,k] > -100).any() and not numpy.isnan(localPvapConsts[k,3])]
        if not formers:
            return None, noFrac, f"No guest in the mixture forms structure {structure}"

        def residual(T, P):
            vaporFugacities = core.PRSV(self.componentData, self._x, T, P, self.interactionParameters)[2]
            f_w = waterFugacity(T, P, waterPhase, vaporFugacities, self._ids, self.componentData)
            f_h = hydrateFugacity(T, P, localPvapConsts, structure, vaporFugacities, self._ids, self.componentData, Ac, Bc, Dc)[0]
            return math.log(f_h/f_w)

        #fsolve does not raise when it fails, so every root is checked against the residual. The initial guess
        #(guessPressure/guessTemperature) can be far off, e.g. when a non-former such as C5H12 is present,
        #so further starting points are tried if the first one does not converge.
        if self.definedVariable == "T":
            T = self.temperature
            f = lambda lnP: residual(T, math.exp(float(numpy.atleast_1d(lnP)[0]))) #solved in ln(P) so P stays positive
            starts = [math.log(self.pressure)] + [math.log(p) for p in (1E6, 1E5, 1E7, 3E7)]
        else:
            P = self.pressure
            f = lambda Tv: residual(abs(float(numpy.atleast_1d(Tv)[0])), P)
            starts = [self.temperature, 275.0, 260.0, 290.0, 305.0]

        message = f"Solver did not converge for structure {structure}"
        for start in starts:
            try:
                sol, info, ier, msg = scipy.optimize.fsolve(f, [start], xtol=1E-9, full_output=True)
                res = float(numpy.atleast_1d(info["fvec"])[0])
                if not math.isfinite(res) or abs(res) > residualTolerance:
                    message = f"Solver did not converge for structure {structure}: {msg}"
                    continue
                if self.definedVariable == "T":
                    P = math.exp(sol[0])
                    #A pure guest whose L-H-L line leans back (C3H8) has two solutions just below its quadruple point.
                    #The hydrate forms first at the lower one, on the vapor side of the vapor pressure.
                    Psat = core.PRSVvaporPressure(self._ids[0], float(T)) if noCompounds == 1 else None
                    if Psat is not None and P > Psat and residual(T, Psat*(1-1E-9)) < 0:
                        P = scipy.optimize.brentq(lambda p: residual(T, p), Psat*1E-3, Psat*(1-1E-9), xtol=1E-3)
                else:
                    T = abs(sol[0])
                frac = hydrateFugacity(T, P, localPvapConsts, structure, core.PRSV(self.componentData, self._x, T, P, self.interactionParameters)[2], self._ids, self.componentData, Ac, Bc, Dc)[1]
                return (P if self.definedVariable == "T" else T), frac, "converged"
            except Exception as e:
                message = f"Structure {structure} failed: {e}"

        return None, noFrac, message

    def _solveAll(self, waterPhase):
        results = {}
        for structure in ("I", "II"):
            value, frac, message = self._solveStructure(structure, waterPhase)
            results[structure] = {"value": value, "frac": frac, "message": message}
        solved = [s for s in results if results[s]["value"] is not None]
        if not solved:
            return results, None
        if self.definedVariable == "T":
            #The stable structure forms at the lowest pressure
            eqStructure = min(solved, key=lambda s: results[s]["value"])
        else:
            #The stable structure forms at the highest temperature
            eqStructure = max(solved, key=lambda s: results[s]["value"])
        return results, eqStructure

    def _freezingPoint(self, T, P):
        return 273.15+freezingPointDepression(self._ids, T, core.PRSV(self.componentData, self._x, 273.15, P, self.interactionParameters)[2], self.componentData, P, self.componentData[:,6])

    def simulation(self):
        freezingPoint = self._freezingPoint(self.temperature, self.pressure)
        waterPhase = "liquid" if self.temperature > freezingPoint else "ice"

        results, eqStructure = self._solveAll(waterPhase)

        #The water phase was chosen from the initial guess. If the solved equilibrium lies on the other side of
        #the freezing point (e.g. a P-defined case that solves below 273 K), solve again with the other phase.
        if eqStructure is not None:
            T = self.temperature if self.definedVariable == "T" else results[eqStructure]["value"]
            P = results[eqStructure]["value"] if self.definedVariable == "T" else self.pressure
            freezingPoint = self._freezingPoint(T, P)
            if (T > freezingPoint) != (waterPhase == "liquid"):
                otherPhase = "ice" if waterPhase == "liquid" else "liquid"
                otherResults, otherStructure = self._solveAll(otherPhase)
                if otherStructure is not None:
                    T2 = self.temperature if self.definedVariable == "T" else otherResults[otherStructure]["value"]
                    if (T2 > freezingPoint) == (otherPhase == "liquid"):
                        waterPhase, results, eqStructure = otherPhase, otherResults, otherStructure

        #Map per-component results back to the order of the componentList passed in
        def toInputOrder(frac):
            out = numpy.zeros((2, len(self.componentList)))
            for k, i in enumerate(self._inputIndex):
                out[:, i] = frac[:, k]
            return out

        self.waterPhase = waterPhase
        self.structureResults = {s: {"value": r["value"], "frac": toInputOrder(r["frac"]), "message": r["message"]} for s, r in results.items()}
        self.eqStructure = eqStructure
        self.freezingPoint = freezingPoint
        self.guestPhase = "V"

        if eqStructure is None:
            if self.definedVariable == "T":
                self.pressure = math.inf
            else:
                self.temperature = math.nan
            self.eqFrac = numpy.zeros((2, len(self.componentList)))
            self.hydrationNumber = None
            self.hydrateDensity = None
            self.storageDensity = None
            return 0

        if self.definedVariable == "T":
            self.pressure = results[eqStructure]["value"]
        else:
            self.temperature = results[eqStructure]["value"]

        #Phase of the guest at equilibrium: L-H-L (or I-H-L) where the guest is a liquid, e.g. CO2 or C3H8 above their vapor pressure
        self.guestPhase = core.guestPhase(self.componentData, self._x, self.temperature, self.pressure, self.interactionParameters)
        internalFrac = results[eqStructure]["frac"]
        self.eqFrac = toInputOrder(internalFrac)
        self.hydrationNumber = core.hydrationNumber(self.eqStructure, internalFrac)
        #hydrateDensity: total hydrate density (kg/m^3); storageDensity: mass of guest per volume of hydrate (kg/m^3)
        self.hydrateDensity, self.storageDensity = core.hydrateDensity(self.eqStructure, internalFrac, self.componentData, self._x, self.temperature, self.pressure)

        return 0
