#This work is licensed under the Creative Commons Attribution-ShareAlike 4.0 International License. To view a copy of this license, visit https://creativecommons.org/licenses/by-sa/4.0/.
#Created by Karsten Kunneman and Amadeu K. Sum at the Colorado School of Mines
#©2025, All Rights Reserved

import numpy
import scipy
import math
import p2f_HydrateCalcLib.core as core
import p2f_HydrateCalcLib.model as model

#REMOVE EVENTUALLY
import warnings
warnings.filterwarnings("ignore")

#Constants
errorMargin = 1E-4 #tested to 1 Pa accuracy difference
R = 8.31446261815324 #m^3 Pa/mol K
boltzmannConstant = 1.380649E-23 #m^2 kg/s^2 K
N_A = 6.022E23

def getComponents():
    IDs = core.fluidData[:, 0].tolist()
    del IDs[0]
    compounds = core.fluidData[:, 1].tolist()
    del compounds[0]
    
    return IDs, compounds

def getInhibitors():
    salts = core.saltData[:,0]
    inhibitors = core.inhibitorData[:,0]
    return salts, inhibitors

#For a given hydrate structure, return its radii and coordination numbers
def getHydrateCellProperties(structure):
    cellProperties = numpy.array(model.hydrateCellProperties.loc[(model.hydrateCellProperties['Structure'] == structure)])
    return cellProperties

#Ensure that the concentration of no organic inhibitor exceeds its individual maximum concentration
def checkMaxConc(inhibitorConcs):
    exceededInhibitors = ""
    for i in range(len(inhibitorConcs)):
        if inhibitorConcs[i] > core.inhibitorData[i][5]:
            exceededInhibitors += str(core.inhibitorData[i][0]) + " "
    return exceededInhibitors

#Minimum concentration (wt%) of one salt or organic inhibitor that lowers the fresh-water equilibrium temperature T
#to TDesired (both in K). kind is "salt" or "organic", index its row in the data file. Returns None if TDesired
#cannot be reached within the limit (the inhibitor's maximum concentration, or maxSaltConc for salts).
maxSaltConc = 40
def getConcentration(T, TDesired, kind, index, betaGas):
    salts, inhibitors = getInhibitors()

    def f(conc):
        saltConcs = [0.]*len(salts)
        inhibitorConcs = [0.]*len(inhibitors)
        (saltConcs if kind == "salt" else inhibitorConcs)[index] = conc
        return core.HuLeeSum(T, saltConcs, inhibitorConcs, betaGas) - TDesired

    if TDesired >= T:
        return 0.
    limit = maxSaltConc if kind == "salt" else float(core.inhibitorData[index][5])
    if f(limit) > 0:
        return None
    return scipy.optimize.brentq(f, 0, limit)

#Upper quadruple point (water-hydrate-vapor-liquid guest) of a pure guest: the temperature (K) and pressure (Pa) where
#the hydrate curve meets the vapor pressure of the guest. None if the guest does not condense on its hydrate curve.
def upperQuadruplePoint(componentID):
    Tc, Pc = core.fluidData[core.fluidData[:, 0] == componentID][0][2:4]
    if Tc < 260: #supercritical on its whole hydrate curve
        return None

    #Solved in P, because the hydrate temperature is single-valued in P even where the L-H-L line leans back
    def f(lnP):
        T = model.KlaudaSandler2003([componentID], [1.], "P", None, math.exp(lnP)).temperature
        Psat = core.PRSVvaporPressure(componentID, T) if math.isfinite(T) and T < Tc else None
        return math.nan if Psat is None else lnP - math.log(Psat)

    previous = None
    for lnP in numpy.linspace(math.log(5E4), math.log(Pc*1E6*0.98), 25):
        value = f(lnP)
        if previous is not None and previous[1] < 0 <= value:
            P = math.exp(scipy.optimize.brentq(f, previous[0], lnP, xtol=1E-8))
            return model.KlaudaSandler2003([componentID], [1.], "P", None, P).temperature, P
        previous = (lnP, value) if math.isfinite(value) else None
    return None

def tempConversion(tempUnit, T, toK):
    if toK == False:
        if tempUnit == "K":
            T = T
        elif tempUnit == "°C":
            T = T - 273.15
        elif tempUnit == "°F":
            T = (T-273.15)*1.8 + 32
    else:
        if tempUnit == "K":
            T = T
        elif tempUnit == "°C":
            T = T + 273.15
        elif tempUnit == "°F":
            T = (T-32)/1.8 + 273.15
    return T
    
def pressureConversion(pressureUnit, P, toMPa):
    if toMPa == False:
        if pressureUnit == "MPa":
            P = P
        elif pressureUnit == "psia":
            P *= 145.038
        elif pressureUnit == "bar":
            P *= 10
    else: 
        if pressureUnit == "MPa":
            P = P
        elif pressureUnit == "psia":
            P /= 145.038
        elif pressureUnit == "bar":
            P /= 10
    return P

def guestComp(thetaSmall, thetaLarge, structure):
    normalizedComps = numpy.zeros(len(thetaSmall))

    for i in range(len(normalizedComps)):
        if structure == "I":
                normalizedComps[i] = 2*thetaSmall[i]+6*thetaLarge[i]
        else:
                normalizedComps[i] = 16*thetaSmall[i]+8*thetaLarge[i]

    fracs = numpy.zeros(len(thetaSmall))
    sumComps = sum(normalizedComps)
    for i in range(len(normalizedComps)):
        if structure == "I":
                fracs[i] = round((2*thetaSmall[i]+6*thetaLarge[i])/sumComps,4)
        else:
                fracs[i] = round((16*thetaSmall[i]+8*thetaLarge[i])/sumComps,4)

    return fracs

#Full data set as rows of a .csv file. points: one dictionary per point (see calculatePoint in app.py), components and
#moleFractions: composition shared by all points, or None if it differs from point to point.
def generateOutput(version, points, componentNames, moleFractions, saltConcs, inhibitorConcs, tempUnit, pressureUnit):
    salts, inhibitors = getInhibitors()
    left = [[name, conc] for name, conc in zip(list(salts) + list(inhibitors), list(saltConcs) + list(inhibitorConcs)) if conc != 0]
    right = [] if moleFractions is None else [[name, round(x*100, 4)] for name, x in zip(componentNames, moleFractions) if x > 0]
    rows = [["P2F Lab :: Gas Hydrate Equilibrium Predictions Calculator"], ["Version " + version], ["Inhibitor", "wt%", "", "Component", "mol%"]]
    for i in range(max(len(left), len(right))):
        rows.append((left[i] if i < len(left) else ["", ""]) + [""] + (right[i] if i < len(right) else ["", ""]))
    rows.append([])
    header = ["T (" + tempUnit + ")", "Inhib. T (" + tempUnit + ")", "P (" + pressureUnit + ")", "Structure", "\u0398_small", "\u0398_large", "\u22c5nH2O", "Density (kg/m^3)", "Storage (kg/m^3)", "Phases", "y_i^H", "beta_gas (1/K)"]
    rows.append(header + ([name + " (mol%)" for name in componentNames] if moleFractions is None else []))

    def number(value, decimals):
        return "" if value is None or not math.isfinite(value) else round(float(value), decimals)

    for p in points:
        solved = p["structure"] is not None
        kept = [i for i, x in enumerate(p["x"]) if x > 0]
        small, large = [[round(float(p["frac"][k][i]), 4) for i in kept] for k in range(2)]
        row = [number(tempConversion(tempUnit, p["T"], False), 3), number(None if p["Tinh"] is None else tempConversion(tempUnit, p["Tinh"], False), 3),
               number(pressureConversion(pressureUnit, p["P"]/1E6, False), 5)]
        if solved:
            row += [p["structure"], str(small), str(large), round(p["n"], 3), round(p["density"], 1), round(p["storage"], 1), p["phase"],
                    str([float(y) for y in guestComp(small, large, p["structure"])]), p["beta"]]
        else:
            row += ["no solution"] + [""]*8
        if moleFractions is None:
            row += [round(x*100, 4) for x in p["x"]]
        rows.append(row)
    return rows

def massToMolFrac(compounds, weightFracs):
    compoundData = numpy.array(core.fluidData[core.fluidData[:, 1] == compounds[0]])
    for i in range(len(compounds) - 1):
        compoundData = numpy.vstack([compoundData, numpy.array(core.fluidData[core.fluidData[:, 1] == compounds[i+1]])])

    molWeights = []
    for i in range(len(compounds)):
        molWeights.append(compoundData[i][9]) #molar mass, column "M" (was column 10, the first Henry's law constant)

    mols = []
    for i in range(len(compounds)):
        mols.append(weightFracs[i]/molWeights[i])

    moleFracs = []
    for i in range(len(compounds)):
        try:
            moleFracs.append(mols[i]/sum(mols)*sum(weightFracs))
        except:
            moleFracs.append(0)
        
    return moleFracs