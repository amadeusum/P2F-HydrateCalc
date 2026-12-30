#This work is licensed under the Creative Commons Attribution-ShareAlike 4.0 International License. To view a copy of this license, visit https://creativecommons.org/licenses/by-sa/4.0/.
#Created by Karsten Kunneman and Amadeu K. Sum at the Colorado School of Mines
#©2025, All Rights Reserved

#Page layout follows the HLS Correlation web app: header, introduction, numbered inputs, table and plot, equations.

import base64
import csv
import html
import io
import math
import re

import numpy
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import simFunctions
import p2f_HydrateCalcLib.core as core
import p2f_HydrateCalcLib.model as model

VERSION = "2.0.0"
VERSION_DATE = "2026.12"
BLUE, RED, INK, MUTE, LINE = "#0b4f8a", "#c1121f", "#10131a", "#5a6070", "#dfe2e8"
TRACE_MAX_PRESSURE = 20E6 #Pa, how far a near-vertical L-H-L line is drawn

st.set_page_config(page_title="P2F Hydrate Calculator", page_icon="thumbnail_P2F_logo(green).png", layout="wide")

IDs, compounds = simFunctions.getComponents()
salts, inhibitors = [list(names) for names in simFunctions.getInhibitors()]
maxConcs = [float(row[5]) for row in core.inhibitorData]

SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SHORT_NAMES = {"Methanol": "MeOH", "Ethanol": "EtOH", "Glycerol": "GLY", "Monoethylene Glycol": "MEG", "Diethylene Glycol": "DEG", "Triethylene Glycol": "TEG"}

def pretty(name):
    return SHORT_NAMES.get(name, name.translate(SUBSCRIPTS))


# ---------------------------------------------------------------- calculations

@st.cache_data(show_spinner=False, max_entries=5000)
def equilibrium(components, moleFractions, definedVariable, value):
    """One equilibrium point. value is T (K) or P (Pa). structure is None if no hydrate structure could be solved."""
    kwargs = {"temperature": value} if definedVariable == "T" else {"pressure": value}
    try:
        m = model.KlaudaSandler2003(list(components), list(moleFractions), definedVariable, **kwargs)
        structure = m.eqStructure
    except (ValueError, ArithmeticError, RuntimeError):
        structure = None
    if structure is None:
        return {"T": value if definedVariable == "T" else math.nan, "P": value if definedVariable == "P" else math.nan,
                "structure": None, "phase": "", "frac": [[0.]*len(components)]*2, "n": None, "density": None, "storage": None}
    return {"T": float(m.temperature), "P": float(m.pressure), "structure": structure, "phase": m.eqPhase,
            "frac": m.eqFrac.tolist(), "n": m.hydrationNumber, "density": m.hydrateDensity, "storage": m.storageDensity}

@st.cache_data(show_spinner=False)
def upperQuadruplePoint(componentID):
    return simFunctions.upperQuadruplePoint(componentID)

def calculatePoint(x, definedVariable, value, saltConcs, inhibitorConcs, customBeta):
    """Equilibrium for the 10 mole fractions x, plus the inhibited temperature from the HLS correlation."""
    p = dict(equilibrium(tuple(IDs), tuple(x), definedVariable, float(value)))
    p["x"] = x
    p["beta"] = p["Tinh"] = None
    if p["structure"] is not None:
        p["beta"] = core.betaGas(p["structure"], customBeta)
        p["Tinh"] = float(core.HuLeeSum(p["T"], saltConcs, inhibitorConcs, p["beta"]))
    return p

def curvePoints(x, definedVariable, low, high, number, inhibited):
    """Points of a smooth curve between low and high, following a near-vertical L-H-L line where there is one."""
    values = numpy.linspace(low, high, number) if definedVariable == "T" else numpy.geomspace(low, high, number)
    points = [calculatePoint(x, definedVariable, v, *inhibited) for v in values]
    line = [p for p in points if p["structure"] is not None]
    guests = [i for i, xi in enumerate(x) if xi > 0]
    quadruple = upperQuadruplePoint(IDs[guests[0]]) if len(guests) == 1 else None
    if quadruple:
        Tq, Pq = quadruple
        inside = low < Tq < high if definedVariable == "T" else low < Pq < high
        if inside:
            line.append(calculatePoint(x, "P", Pq, *inhibited))
            #No solution above the quadruple point when T is given: the line leans back, so it is followed in P
            if definedVariable == "T" and any(p["structure"] is None and p["T"] > Tq for p in points):
                line += [calculatePoint(x, "P", v, *inhibited) for v in numpy.geomspace(Pq*1.01, TRACE_MAX_PRESSURE, 12)]
    line = [p for p in line if p["structure"] is not None]
    line.sort(key=lambda p: p["P"])
    return points, line, quadruple


# ---------------------------------------------------------------- page style

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400;1,500&display=swap');
:root{--ink:#10131a;--mute:#5a6070;--line:#dfe2e8;--pan:#f6f7f9;--pru:#0b4f8a;--car:#c1121f;--side:max(5vw,16px,calc((100vw - 1240px)/2))}
html,body,.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp button,.stApp h1,.stApp h2,.stApp table{font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
[data-testid=stHeader]{background:transparent;height:0;min-height:0}
[data-testid=stDecoration],#MainMenu{display:none}
[data-testid=stMainBlockContainer]{max-width:none;padding:0}
[data-testid=stMainBlockContainer]>div>[data-testid=stVerticalBlock]{gap:0}
[data-testid=stHeaderActionElements]{display:none}
.stApp h2{font-size:21px;font-weight:600;letter-spacing:-.01em;margin:0 0 12px;padding:0;color:var(--ink)}
.stApp .small{font-size:13.5px;line-height:1.5;color:var(--mute);margin:0 0 8px}
.stApp a{color:var(--pru);text-underline-offset:2px}
.element-container:has(style:only-child){display:none}
/* bands */
.st-key-inputs,.st-key-results,.st-key-method,.st-key-foot{padding:22px var(--side)}
.st-key-results{background:var(--pan);padding-top:32px;padding-bottom:36px}
.st-key-method{padding-top:44px}
.st-key-foot{padding-top:0;padding-bottom:40px}
.st-key-method [data-testid=stMarkdownContainer],.st-key-method .stLatex,.st-key-foot [data-testid=stMarkdownContainer]{max-width:900px}
.st-key-method{gap:14px}
/* header */
.hero{background:linear-gradient(115deg,#0d1a22 0%,#13303d 60%,#1d4a5c 100%);color:#eef3f5;padding:clamp(28px,4vw,52px) var(--side)}
.hero .in{display:grid;grid-template-columns:auto minmax(0,1fr);gap:clamp(20px,3.5vw,48px);align-items:center}
.hero img{display:block;width:clamp(180px,22vw,260px);height:auto}
.hero .tb{border-left:1px solid rgba(255,255,255,.22);padding-left:clamp(20px,3.5vw,48px)}
.stApp .hero h1{font-size:clamp(30px,4vw,44px);line-height:1.08;font-weight:700;letter-spacing:-.02em;color:#fff;margin:0 0 10px;padding:0;text-wrap:balance}
.stApp .hero p.sub{font-size:18px;line-height:1.4;margin:0 0 14px;color:#cfdde3;max-width:60ch;text-wrap:balance}
.hero .ver{display:inline-block;font-size:14px;padding:3px 10px;border:1px solid rgba(255,255,255,.3);border-radius:999px;color:#e5edf0;margin:0 0 12px}
.stApp .hero p.aff{font-size:14px;color:#a9bec7;margin:0}
.stApp .hero p.contact{margin:10px 0 0;padding-top:10px;border-top:1px solid rgba(255,255,255,.16);font-size:14px;color:#cfdde3}
.hero .contact svg{vertical-align:-3px;margin-right:8px;color:#8fc3d6}
.hero .contact strong{font-weight:600;color:#fff}
.stApp .hero a{color:#9fd3e6}
/* introduction */
.intro{padding:clamp(24px,4vw,56px) var(--side) 8px;display:grid;grid-template-columns:minmax(0,4fr) minmax(0,7fr);gap:clamp(20px,3.5vw,48px);align-items:start;color:var(--ink)}
.stApp .intro p{margin:0 0 10px;font-size:16px;line-height:1.55}
.stApp .intro p.small{font-size:13.5px}
.stApp .steps{list-style:none;margin:0;padding:0;border-top:1px solid var(--line)}
.stApp .steps li{display:grid;grid-template-columns:2em minmax(0,11em) minmax(0,1fr);gap:4px 12px;margin:0;padding:9px 0;border-bottom:1px solid var(--line);align-items:baseline;font-size:16px}
.steps .n{font-weight:600;color:var(--pru)}
.stApp .steps li.out{grid-template-columns:2em minmax(0,1fr);border-bottom:0;color:var(--mute);font-size:15px}
/* inputs */
.leg{font-weight:600;font-size:17px;border-top:1px solid var(--line);padding-top:12px;margin:4px 0 0;color:var(--ink)}
.st-key-inputs [data-testid=stVerticalBlock]{gap:9px}
.st-key-inputs [data-testid=stHorizontalBlock]{gap:9px 14px}
.st-key-row1>div>[data-testid=stHorizontalBlock],.st-key-row1>[data-testid=stHorizontalBlock],.st-key-row2>div>[data-testid=stHorizontalBlock],.st-key-row2>[data-testid=stHorizontalBlock]{gap:18px clamp(20px,3vw,40px)}
[data-testid=stNumberInput] button{display:none}
[data-testid=stNumberInputContainer]{border:1px solid var(--line);border-radius:6px;background:#fff}
[data-testid=stNumberInput] input{background:#fff;font-size:16px}
[data-testid=stNumberInput] input:disabled{background:var(--pan);color:var(--mute);-webkit-text-fill-color:var(--mute)}
[data-testid=stWidgetLabel] p{font-size:14px;color:var(--ink)}
[data-testid=stWidgetLabel] em{font-style:normal;color:var(--mute);font-size:13px}
.st-key-inputs [data-testid=InputInstructions]{display:none}
.stButton button,.stDownloadButton button{min-height:44px;border-radius:6px;border:1px solid var(--line);background:var(--pan);color:var(--ink)}
.st-key-results .stDownloadButton button{background:#fff}
/* segmented choices */
.stRadio>div[role=radiogroup]{display:flex;flex-wrap:nowrap;gap:0;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#fff}
.stRadio,.stRadio>div{width:100%}
.stRadio [role=radiogroup]>label{flex:1;justify-content:center;margin:0;padding:9px 8px;cursor:pointer}
.stRadio [role=radiogroup]>label>div:first-child{display:none}
.stRadio [role=radiogroup]>label p{font-size:15px;text-align:center}
.stRadio [role=radiogroup]>label:has(input:checked){background:var(--ink)}
.stRadio [role=radiogroup]>label:has(input:checked) p{color:#fff}
.stRadio [role=radiogroup]>label:has(input:focus-visible){outline:2px solid var(--pru);outline-offset:-2px}
.st-key-task,.st-key-task .stRadio{max-width:640px!important;margin-bottom:8px}
.leg,.intro,.hero,.key,.stApp [data-baseweb=select]{font-family:Inter,system-ui,sans-serif}
.stApp [data-testid=stMarkdownContainer]:has(>.leg,>.small,>.key,>.msg,>.tbl,>.coef,>h2){margin-bottom:0}
.st-key-inputs [data-baseweb=select]>div,.st-key-inputs [data-testid=stTextInputRootElement]{background:#fff;border:1px solid var(--line);border-radius:6px}
[data-testid=stTextInputRootElement] input:disabled{background:var(--pan)}
@media(min-width:901px){.st-key-row1 [data-testid=stHorizontalBlock],.st-key-row2 [data-testid=stHorizontalBlock],.st-key-results [data-testid=stHorizontalBlock]{flex-wrap:nowrap}
 .st-key-inputs [data-testid=stColumn],.st-key-results [data-testid=stColumn]{min-width:0}}
/* results */
.tbl{max-height:520px;overflow:auto;border-top:1px solid var(--line)}
.stApp .tbl table,.stApp table.coef{border-collapse:collapse;width:100%;font-size:15px;margin:0;color:var(--ink)}
.stApp .tbl th,.stApp .tbl td,.stApp table.coef th,.stApp table.coef td{padding:6px;border:0;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.stApp .tbl th,.stApp table.coef th{font-weight:600;font-size:13.5px;line-height:1.25;white-space:normal;vertical-align:bottom;color:var(--ink)}
.tbl th{position:sticky;top:0;background:var(--pan)}
.stApp .tbl th:first-child,.stApp .tbl td:first-child,.stApp table.coef th:first-child,.stApp table.coef td:first-child{text-align:left}
.stApp table.coef{max-width:420px;margin:8px 0 16px}
.stApp p.msg{color:var(--car);font-size:14px;margin:0 0 6px}
.key{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--ink)}
.key i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:6px}
.key i.dot{width:9px;height:9px;border-radius:50%;border:1.5px solid var(--ink)}
.st-key-method p,.st-key-method li{font-size:16px;line-height:1.55}
.st-key-method .katex-display{text-align:left;overflow-x:auto;overflow-y:hidden;margin:0;padding:8px 0 8px 14px;border-left:2px solid var(--line)}
.st-key-method .katex-display>.katex{text-align:left}
.stApp p.disc{font-size:13.5px;line-height:1.55;color:var(--mute);margin:0;padding-top:10px}
.stApp p.disc.first{border-top:1px solid var(--line);padding-top:20px}
[data-testid=stMain]{overflow-x:clip}
.stMarkdown,.element-container,[data-testid=stMarkdownContainer]{max-width:100%}
@media(max-width:900px){.intro{grid-template-columns:minmax(0,1fr)}}
@media(max-width:700px){.hero .in{grid-template-columns:minmax(0,1fr)}.hero .tb{border-left:0;padding-left:0;border-top:1px solid rgba(255,255,255,.22);padding-top:18px}
 .stApp .steps li{grid-template-columns:2em minmax(0,1fr)}.steps li>span:last-child{grid-column:2}
 .st-key-inputs [data-testid=stColumn] [data-testid=stHorizontalBlock]{flex-wrap:nowrap}
 .st-key-inputs [data-testid=stColumn] [data-testid=stColumn]{min-width:0;flex:1 1 0}
 .st-key-inputs .st-key-modes [data-testid=stHorizontalBlock]{flex-direction:column}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def imageData(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

st.markdown(f"""<header class="hero"><div class="in">
<a href="https://people.mines.edu/asum/"><img src="data:image/png;base64,{imageData('thumbnail_P2F_logo(green) (FULL).png')}" alt="Phases to Flow Laboratory"></a>
<div class="tb">
<h1>Gas Hydrate Equilibrium Calculator</h1>
<p class="sub">Prediction of gas hydrate phase equilibria for pure and mixed gases, with salts and organic inhibitors</p>
<div><span class="ver">Version {VERSION} ({VERSION_DATE})</span></div>
<p class="aff">Phases to Flow Laboratory · Colorado School of Mines, Golden, CO</p>
<p class="contact"><svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M3 6h18v12H3z M3 6l9 7 9-7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>For questions, contact <strong>Amadeu K. Sum</strong> · <a href="mailto:asum@mines.edu">asum@mines.edu</a></p>
</div></div></header>
<section class="intro"><div>
<h2>What it calculates</h2>
<p>The equilibrium temperature and pressure, structure and composition of gas hydrates, from the composition of the gas.</p>
<p>The Klauda-Sandler fugacity model gives the fresh-water curve. The Hu-Lee-Sum (HLS) correlation then shifts it for any combination of salts and organic inhibitors.</p>
<p class="small">Working equations are under <a href="#method">How it is calculated</a>.</p>
</div><div>
<h2>How to use it</h2>
<ol class="steps">
<li><span class="n">1</span><b>Gas composition</b><span>Enter mole or mass fractions. They are normalized for you.</span></li>
<li><span class="n">2</span><b>Salts</b><span>Enter each salt in wt% based on water, within its solubility.</span></li>
<li><span class="n">3</span><b>Organic inhibitors</b><span>Enter wt% based on the salt solution, up to the maximum shown.</span></li>
<li><span class="n">4</span><b><i>β</i><sub>gas</sub></b><span>Keep the typical value for the structure, or enter your own.</span></li>
<li><span class="n">5</span><b>Units</b><span>Choose the temperature and pressure units.</span></li>
<li><span class="n">6</span><b>Points</b><span>Choose a range, a single point, or a file with your own data.</span></li>
<li class="out"><span class="n">→</span><span>Results update after each entry. You can save the full data set and the plot.</span></li>
</ol></div></section>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- inputs

ss = st.session_state
#Range and point inputs are kept here in K and Pa, so that they survive a change of units
ss.setdefault("si", {"Tmin": 263.15, "Tmax": 288.15, "Pmin": 1.5E6, "Pmax": 15E6, "T": 278.15, "P": 5E6, "Tfresh": 283.15, "Twanted": 278.15})

def heading(text):
    st.markdown(f'<div class="leg">{text}</div>', unsafe_allow_html=True)

def small(text):
    st.markdown(f'<p class="small">{text}</p>', unsafe_allow_html=True)

def message(text):
    st.markdown(f'<p class="msg" role="alert">{html.escape(text)}</p>', unsafe_allow_html=True)

def T_out(T):
    return simFunctions.tempConversion(tempUnit, T, False)

def P_out(P):
    return simFunctions.pressureConversion(pressureUnit, P/1E6, False)

def siInput(name, label):
    """Number input for a temperature (name starts with T) or pressure in the chosen units; returns K or Pa."""
    isT = name[0] == "T"
    unit = tempUnit if isT else pressureUnit
    key = f"{name}_{unit}"
    toSI = (lambda v: simFunctions.tempConversion(unit, v, True)) if isT else (lambda v: simFunctions.pressureConversion(unit, v, True)*1E6)
    if key not in ss:
        ss[key] = float(round(T_out(ss.si[name]) if isT else P_out(ss.si[name]), 2 if isT else 3))
    def store():
        if ss[key] is not None:
            ss.si[name] = toSI(ss[key])
    value = st.number_input(f"{label} ({unit})", key=key, step=None, format="%.2f" if isT else "%.3f", on_change=store)
    return toSI(value) if value is not None else ss.si[name]

def grid(names, order, prefix, limits=None, default=None):
    """Three-column grid of number inputs; order lists the row of the data file for each cell, None for an empty cell."""
    for start in range(0, len(order), 3):
        for column, i in zip(st.columns(3), order[start:start+3]):
            if i is None:
                continue
            with column:
                key = f"{prefix}{i}"
                if key not in ss:
                    ss[key] = default[i] if default else 0.
                label = pretty(names[i]) + (f" · max {limits[i]:g}" if limits else "")
                st.number_input(label, min_value=0., step=None, format="%g", key=key, help=None)
    return [float(ss.get(f"{prefix}{i}") or 0.) for i in range(len(names))]

def clearConcentrations():
    for prefix, names in (("salt", salts), ("org", inhibitors)):
        for i in range(len(names)):
            ss[f"{prefix}{i}"] = 0.

with st.container(key="inputs"):
    with st.container(key="task"):
        task = st.radio("Calculation", ["Hydrate equilibrium", "Minimum inhibitor concentration"], horizontal=True, label_visibility="collapsed")
    equilibriumTask = task == "Hydrate equilibrium"

    saltConcs, inhibitorConcs, customBeta = [0.]*len(salts), [0.]*len(inhibitors), None

    with st.container(key="row1"):
        gasColumn, saltColumn, organicColumn = st.columns([1.05, 1.05, 1])
        with gasColumn:
            heading("1. Gas composition")
            basis = st.radio("Basis", ["Mole fraction", "Mass fraction"], horizontal=True, label_visibility="collapsed")
            fractions = grid(compounds, list(range(len(compounds))) + [None, None], "gas", default=[1.] + [0.]*(len(compounds)-1))
            total = sum(fractions)
            moleFractions = None
            if total > 0:
                moleFractions = [float(v) for v in (fractions if basis == "Mole fraction" else simFunctions.massToMolFrac(compounds, fractions))]
                moleFractions = [v/sum(moleFractions) for v in moleFractions]
                note = f"Sum: {total:.4g}" + ("" if abs(total-1) < 5E-5 else ", normalized to 1")
                if basis == "Mass fraction":
                    note += ".<br>Mole fractions: " + ", ".join(f"{pretty(c)} {x:.4f}" for c, x in zip(compounds, moleFractions) if x > 0)
                small(note)
        with saltColumn:
            if equilibriumTask:
                heading("2. Salt concentration")
                small("wt% based on water amount. Each salt is limited to its solubility in solution.")
                #Rows by cation (Na, K, Ca, Zn, Mg, NH4); columns chloride, bromide, formate
                order = ["NaCl", "NaBr", "NaHCOO", "KCl", "KBr", "KHCOO", "CaCl2", "CaBr2", None, "ZnCl2", "ZnBr2", None, "MgCl2", "NH4Cl", None]
                saltConcs = grid(salts, [None if s is None else salts.index(s) for s in order], "salt")
            else:
                heading("2. Temperatures")
                small("The fresh-water equilibrium temperature, and the temperature you want hydrates to form at instead.")
                tempUnitSlot = st.container()
        with organicColumn:
            if equilibriumTask:
                heading("3. Organic inhibitor concentration")
                small("wt% based on the salt aqueous solution. Maximum concentration shown with each name.")
                inhibitorConcs = grid(inhibitors, list(range(len(inhibitors))), "org", limits=maxConcs)
            heading(("4" if equilibriumTask else "3") + ". Value for <i>β</i><sub>gas</sub>")
            c1, c2 = st.columns(2)
            with c1:
                betaChoice = st.selectbox("Option", ["Typical", "Custom"])
            with c2:
                if betaChoice.startswith("Custom"):
                    customBeta = st.number_input("βgas (1/K)", min_value=0., value=core.typicalBetaGas["I"], step=None, format="%g")
                else:
                    st.text_input("βgas (1/K)", "sI or sII value", disabled=True)
            small(f"Typical values: sI {core.typicalBetaGas['I']:g}, sII {core.typicalBetaGas['II']:g}. The structure is the one the model predicts.")
            if equilibriumTask:
                st.button("Set all concentrations to zero", on_click=clearConcentrations)

    upload = None
    if equilibriumTask:
        with st.container(key="row2"):
            unitColumn, pointColumn = st.columns([1.05, 2.05])
            with unitColumn:
                heading("5. Units")
                tempUnit = st.radio("Temperature", ["K", "°C", "°F"], horizontal=True, index=1)
                pressureUnit = st.radio("Pressure", ["MPa", "bar", "psia"], horizontal=True, index=1)
            with pointColumn:
                heading("6. Points to calculate")
                with st.container(key="modes"):
                    c1, c2 = st.columns(2)
                with c1:
                    pointMode = st.radio("Points", ["Range", "Single point", "From file"], horizontal=True)
                with c2:
                    given = st.radio("Given", ["Temperature", "Pressure"], horizontal=True)
                definedVariable = given[0]
                if pointMode == "Range":
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        rangeLow = siInput(definedVariable + "min", "Minimum")
                    with c2:
                        rangeHigh = siInput(definedVariable + "max", "Maximum")
                    with c3:
                        noPoints = int(st.number_input("Number of points", 2, 200, 25, 1))
                elif pointMode == "Single point":
                    c1, c2 = st.columns(2)
                    with c1:
                        single = siInput(definedVariable, given)
                else:
                    upload = st.file_uploader("CSV or Excel file with a header row", ["csv", "xlsx"])
                    small("One row per point: temperature, pressure, and optionally the mole fraction of each gas. If both temperature and pressure are filled in, they are plotted as data and compared with the model.")
                    with open("Input Template.csv", "rb") as f:
                        st.download_button("Download file template", f.read(), file_name="Input Template.csv", mime="text/csv")
    else:
        pressureUnit = "bar"
        with tempUnitSlot:
            tempUnit = st.radio("Temperature unit", ["K", "°C", "°F"], horizontal=True, index=1)
            c1, c2 = st.columns(2)
            with c1:
                Tfresh = siInput("Tfresh", "Fresh water")
            with c2:
                Twanted = siInput("Twanted", "With inhibitor")

inhibited = (saltConcs, inhibitorConcs, customBeta)
hasInhibitor = sum(saltConcs) + sum(inhibitorConcs) > 0


# ---------------------------------------------------------------- input file

def readUpload(file):
    """Returns (rows, comparable). rows holds T (K), P (Pa), either may be NaN, and x (mole fractions or None)."""
    if file.name.lower().endswith(".xlsx"):
        book = pd.ExcelFile(file)
        sheet = st.selectbox("Sheet", book.sheet_names) if len(book.sheet_names) > 1 else book.sheet_names[0]
        table = book.parse(sheet)
    else:
        table = pd.read_csv(file, encoding="utf-8-sig")
    table.columns = [str(c).strip() for c in table.columns]
    if table.shape[1] == 0 or table.empty:
        raise ValueError("The file has no rows of data.")

    def guess(names):
        matches = [c for c in table.columns if re.split(r"[\s(\[,_]", c.lower())[0] in names]
        return matches[0] if matches else None
    choices = ["(none)"] + list(table.columns)
    found = {"T": guess(("t", "temp", "temp.", "temperature")), "P": guess(("p", "pres", "pres.", "press", "pressure"))}

    def unitOf(column, units, fallback):
        #Unit in the header, such as "T (K)" or "P [bar]"
        inside = re.search(r"[(\[]\s*°?\s*([A-Za-z]+)\s*[)\]]", column or "")
        return units.get(inside.group(1).lower(), fallback) if inside else fallback
    tUnits, pUnits = ["K", "°C", "°F"], ["MPa", "bar", "psia"]
    c = st.columns(4)
    with c[0]:
        tColumn = st.selectbox("Temperature column", choices, index=choices.index(found["T"]) if found["T"] else 0)
    with c[1]:
        tU = st.selectbox("Unit", tUnits, index=tUnits.index(unitOf(tColumn, {"k": "K", "c": "°C", "f": "°F"}, tempUnit)), key="fileTUnit" + tColumn)
    with c[2]:
        pColumn = st.selectbox("Pressure column", choices, index=choices.index(found["P"]) if found["P"] else 0)
    with c[3]:
        pU = st.selectbox("Unit", pUnits, index=pUnits.index(unitOf(pColumn, {"mpa": "MPa", "bar": "bar", "bara": "bar", "psia": "psia", "psi": "psia"}, pressureUnit)), key="filePUnit" + pColumn)

    blank = pd.Series(math.nan, index=table.index)
    T = blank if tColumn == "(none)" else pd.to_numeric(table[tColumn], errors="coerce")
    P = blank if pColumn == "(none)" else pd.to_numeric(table[pColumn], errors="coerce")
    gasColumns = {i: name for i, name in enumerate(compounds) if name in table.columns}
    rows, previous = [], None
    for index in table.index:
        x = None
        if gasColumns:
            values = pd.to_numeric(table.loc[index, list(gasColumns.values())], errors="coerce").fillna(0).clip(lower=0)
            if values.sum() > 0:
                x = [0.]*len(compounds)
                for i, name in gasColumns.items():
                    x[i] = float(values[name]/values.sum())
        x = previous = x or previous #a row without a composition repeats the one above it
        t = simFunctions.tempConversion(tU, float(T[index]), True)
        p = simFunctions.pressureConversion(pU, float(P[index]), True)*1E6
        if math.isfinite(t) or math.isfinite(p):
            rows.append({"T": t, "P": p if p > 0 else math.nan, "x": x})
    return rows


# ---------------------------------------------------------------- table and plot

def cell(value, decimals):
    return "–" if value is None or not math.isfinite(value) else f"{value:.{decimals}f}"

def pressureText(P):
    if P is None or not math.isfinite(P):
        return "–"
    value = P_out(P)
    return f"{value:.0f}" if value >= 1000 else f"{value:.4g}" if value < 1 else f"{value:.2f}"

def resultTable(points, data=None):
    head = ["#", f"Fresh <i>T</i> ({tempUnit})", f"<i>P</i> ({pressureUnit})"]
    if hasInhibitor:
        head += [f"Inhibited <i>T</i> ({tempUnit})", "Δ<i>T</i>"]
    head += ["Structure", "Phases"]
    if data:
        head += [f"Data <i>T</i> ({tempUnit})", f"Data <i>P</i> ({pressureUnit})", "<i>T</i> model − data"]
    scale = 1.8 if tempUnit == "°F" else 1.
    body = ""
    for i, p in enumerate(points):
        ok = p["structure"] is not None
        row = [str(i+1), cell(T_out(p["T"]), 2), pressureText(p["P"])]
        if hasInhibitor:
            row += [cell(T_out(p["Tinh"]), 2), cell((p["T"]-p["Tinh"])*scale, 2)] if ok else ["–", "–"]
        row += ["s" + p["structure"], p["phase"]] if ok else ["–", "no solution"]
        if data:
            d = data[i]
            row += [cell(T_out(d["T"]), 2), pressureText(d["P"]), cell(None if d["dT"] is None else d["dT"]*scale, 2)]
        body += "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    st.markdown('<div class="tbl"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + f"</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)

def plot(line, points, data=None):
    solved = [p for p in points if p["structure"] is not None]
    fig = go.Figure()
    hover = "%{x:.2f} " + tempUnit + "<br>%{y:.4g} " + pressureUnit + "<extra>%{fullData.name}</extra>"
    if line and hasInhibitor:
        xs = [T_out(p["T"]) for p in line] + [T_out(p["Tinh"]) for p in reversed(line)]
        ys = [P_out(p["P"]) for p in line] + [P_out(p["P"]) for p in reversed(line)]
        fig.add_scatter(x=xs, y=ys, fill="toself", fillcolor="rgba(193,18,31,.1)", line={"width": 0}, mode="lines", hoverinfo="skip")
    for key, name, colour in [("T", "Fresh water", BLUE)] + ([("Tinh", "Inhibited system", RED)] if hasInhibitor else []):
        if line:
            fig.add_scatter(x=[T_out(p[key]) for p in line], y=[P_out(p["P"]) for p in line], mode="lines", name=name, line={"color": colour, "width": 2.25}, hoverinfo="skip")
        fig.add_scatter(x=[T_out(p[key]) for p in solved], y=[P_out(p["P"]) for p in solved], mode="markers", name=name,
                        marker={"color": colour, "size": 10 if len(solved) == 1 else 5.5}, hovertemplate=hover)
    if data:
        both = [d for d in data if math.isfinite(d["T"]) and math.isfinite(d["P"])]
        if both:
            fig.add_scatter(x=[T_out(d["T"]) for d in both], y=[P_out(d["P"]) for d in both], mode="markers", name="Data from file",
                            marker={"color": "#fff", "size": 9, "line": {"color": INK, "width": 1.5}}, hovertemplate=hover)
    axis = {"gridcolor": LINE, "linecolor": LINE, "zeroline": False, "tickfont": {"size": 13, "color": MUTE}, "title_font": {"size": 13, "color": MUTE}, "automargin": True}
    fig.update_xaxes(title=f"Temperature ({tempUnit})", **axis)
    shown = [y for trace in fig.data for y in trace.y or [] if y and y > 0]
    ticks = [k*10.**e for e in range(-5, 7) for k in (1, 2, 5) if shown and min(shown)/2.5 <= k*10.**e <= max(shown)*2.5]
    fig.update_yaxes(title=f"Pressure ({pressureUnit})", type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks], **axis)
    fig.update_layout(height=520, margin={"l": 58, "r": 14, "t": 34, "b": 44}, showlegend=False, plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font={"family": "Inter, Arial, sans-serif"},
                      annotations=[{"text": "P2F Lab", "xref": "paper", "yref": "paper", "x": .985, "y": .02, "showarrow": False, "font": {"size": 12, "color": "#9aa1b0"}}])
    keys = f'<span><i style="background:{BLUE}"></i>Fresh water</span>'
    if hasInhibitor:
        keys += f'<span><i style="background:{RED}"></i>Inhibited system</span>'
    if data and both:
        keys += '<span><i class="dot"></i>Data from file</span>'
    st.markdown(f'<div class="key">{keys}<span style="color:{MUTE}">Pressure on log scale</span></div>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config={
        "displaylogo": False, "displayModeBar": True, "modeBarButtons": [["toImage", "resetScale2d"]],
        "toImageButtonOptions": {"format": "png", "filename": "P2F_hydrate_curve", "scale": 3}})
    small("Use the camera button on the plot to save it as a PNG.")

def downloadData(points, sharedComposition):
    text = io.StringIO()
    csv.writer(text).writerows(simFunctions.generateOutput(f"{VERSION} ({VERSION_DATE})", points, compounds, sharedComposition, saltConcs, inhibitorConcs, tempUnit, pressureUnit))
    st.download_button("Save full data set (CSV)", text.getvalue().encode("utf-8-sig"), file_name="P2F_hydrate_data.csv", mime="text/csv")
    small("Includes cage occupancies, hydration number, hydrate density, gas storage density, phases and hydrate composition for each point.")

def singleDetails(p):
    rows = [("Hydration number", cell(p["n"], 2)), ("Hydrate density (kg/m³)", cell(p["density"], 1)), ("Gas storage density (kg/m³)", cell(p["storage"], 1))]
    guests = [i for i, x in enumerate(p["x"]) if x > 0]
    y = simFunctions.guestComp([p["frac"][0][i] for i in guests], [p["frac"][1][i] for i in guests], p["structure"])
    st.markdown('<table class="coef"><tbody>' + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</tbody></table>"
                '<table class="coef"><thead><tr><th>Guest</th><th>Small cage occupancy</th><th>Large cage occupancy</th><th>Mole fraction in hydrate</th></tr></thead><tbody>'
                + "".join(f"<tr><td>{pretty(compounds[i])}</td><td>{p['frac'][0][i]:.4f}</td><td>{p['frac'][1][i]:.4f}</td><td>{v:.4f}</td></tr>" for i, v in zip(guests, y)) + "</tbody></table>", unsafe_allow_html=True)

def inputProblems():
    problems = [f"{pretty(n)} is above its {m:g} wt% maximum" for n, c, m in zip(inhibitors, inhibitorConcs, maxConcs) if c > m]
    if sum(core.effectiveSaltConcs(saltConcs)) >= 100 or sum(saltConcs) >= 100:
        problems.append("The salts add up to 100 wt% or more")
    if customBeta is not None and not customBeta > 0:
        problems.append("Enter a positive βgas value")
    return problems

def showEquilibrium():
    data = quadruple = None
    if pointMode == "From file":
        if upload is None:
            small("Upload a file under step 6 to see its results here.")
            return
        try:
            rows = readUpload(upload)
        except Exception as e:
            message(f"The file could not be read: {e}")
            return
        key = "T" if definedVariable == "T" else "P"
        usable = [r for r in rows if math.isfinite(r[key]) and (r["x"] or moleFractions)]
        if len(usable) < len(rows):
            message(f"{len(rows)-len(usable)} row(s) skipped: no {given.lower()} or no gas composition.")
        if not usable:
            message(f"No rows to calculate. Check that the {given.lower()} column is the right one.")
            return
        if len(usable) > 500:
            message("Only the first 500 rows are calculated.")
            usable = usable[:500]
        for r in usable:
            r["x"] = r["x"] or moleFractions
        points = [calculatePoint(r["x"], definedVariable, r[key], *inhibited) for r in usable]
        shared = usable[0]["x"] if all(numpy.allclose(r["x"], usable[0]["x"], atol=1E-6) for r in usable) else None
        low, high = min(r[key] for r in usable), max(r[key] for r in usable)
        #A smooth curve only makes sense for one composition
        line = curvePoints(shared, definedVariable, low, high, 40, inhibited)[1] if shared and high > low else []
        data = [{"T": r["T"], "P": r["P"], "dT": None} for r in usable]
        for d, r in zip(data, usable):
            if math.isfinite(d["T"]) and math.isfinite(d["P"]):
                atP = calculatePoint(r["x"], "P", d["P"], *inhibited)
                if atP["structure"] is not None:
                    d["dT"] = (atP["Tinh"] if hasInhibitor else atP["T"]) - d["T"]
        if not any(math.isfinite(d["T"]) and math.isfinite(d["P"]) for d in data):
            data = None
    else:
        if moleFractions is None:
            message("Enter at least one gas under step 1.")
            return
        shared = moleFractions
        if pointMode == "Range":
            low, high = rangeLow, rangeHigh
            if definedVariable == "T" and not 150 <= min(low, high) <= max(low, high) <= 350:
                message("Temperatures must be between 150 and 350 K (−123 and 77 °C).")
                return
            if definedVariable == "P" and not 1E3 <= min(low, high) <= max(low, high) <= 5E8:
                message("Pressures must be between 0.001 and 500 MPa.")
                return
            if not high > low:
                message("The maximum must be larger than the minimum.")
                return
            points, line, quadruple = curvePoints(shared, definedVariable, low, high, noPoints, inhibited)
        else:
            if definedVariable == "T" and not 150 <= single <= 350 or definedVariable == "P" and not 1E3 <= single <= 5E8:
                message("The value is outside the range of the model (150 to 350 K, 0.001 to 500 MPa).")
                return
            points = [calculatePoint(shared, definedVariable, single, *inhibited)]
            around = (single-8, single+8) if definedVariable == "T" else (single/3, single*3)
            line, quadruple = curvePoints(shared, definedVariable, *around, 25, inhibited)[1:]

    tableColumn, figureColumn = st.columns([1.15, 1] if data else [1, 1.1], gap="large")
    unsolved = [p for p in points if p["structure"] is None]
    with tableColumn:
        resultTable(points, data)
        if len(points) == 1 and not unsolved:
            singleDetails(points[0])
        if data:
            dT = [abs(d["dT"]) for d in data if d["dT"] is not None]
            if dT:
                scale = 1.8 if tempUnit == "°F" else 1.
                small(f"Average absolute deviation in <i>T</i> at the data pressure: <b>{sum(dT)/len(dT)*scale:.2f} {tempUnit}</b> over {len(dT)} points (largest {max(dT)*scale:.2f})"
                      + (", inhibited curve against data." if hasInhibitor else "."))
        downloadData(points, shared)
    with figureColumn:
        if unsolved:
            text = f"{len(unsolved)} point(s) have no hydrate equilibrium."
            if quadruple and definedVariable == "T" and any(p["T"] > quadruple[0] for p in unsolved):
                text += f" Above {T_out(quadruple[0]):.2f} {tempUnit} the guest is a liquid and the boundary is nearly vertical, so it is drawn from pressure instead. Set Given to Pressure to tabulate it."
            message(text)
        plot(line, points, data)
        if any(p["phase"].endswith("-L") for p in points + line):
            small("L-H-L: liquid water, hydrate and liquid guest, above the vapor pressure of the guest.")

def showMinimumConcentration():
    if moleFractions is None:
        message("Enter at least one gas under step 1.")
        return
    if customBeta is not None and not customBeta > 0:
        message("Enter a positive βgas value.")
        return
    if not Twanted < Tfresh:
        message("The temperature with inhibitor must be below the fresh-water temperature.")
        return
    if not 200 <= Twanted <= Tfresh <= 350:
        message("Temperatures must be between 200 and 350 K.")
        return
    p = calculatePoint(moleFractions, "T", Tfresh, saltConcs, inhibitorConcs, customBeta)
    if p["structure"] is None:
        message("This gas has no hydrate equilibrium at the fresh-water temperature.")
        return
    scale = 1.8 if tempUnit == "°F" else 1.
    small(f"Fresh water: s{p['structure']} hydrate, {p['phase']}, at {T_out(Tfresh):.2f} {tempUnit} and {pressureText(p['P'])} bar ({P_out(p['P'])*14.5038:.0f} psia). "
          f"Lowering the temperature by {(Tfresh-Twanted)*scale:.2f} {tempUnit} at this pressure needs one of these, used alone:")
    def rows(kind, names, limits):
        body = ""
        for i, name in enumerate(names):
            conc = simFunctions.getConcentration(Tfresh, Twanted, kind, i, p["beta"])
            body += f"<tr><td>{pretty(name)}</td><td>{'not reached' if conc is None else f'{conc:.1f}'}</td><td>{limits[i]:g}</td></tr>"
        return body
    c1, c2 = st.columns(2, gap="large")
    for column, title, last, kind, names, limits in ((c1, "Salt", "Limit used", "salt", salts, [simFunctions.maxSaltConc]*len(salts)), (c2, "Organic inhibitor", "Maximum", "organic", inhibitors, maxConcs)):
        with column:
            st.markdown(f'<div class="tbl"><table><thead><tr><th>{title}</th><th>Minimum wt%</th><th>{last} (wt%)</th></tr></thead><tbody>{rows(kind, names, limits)}</tbody></table></div>', unsafe_allow_html=True)
            small("wt% based on water amount. Solubility is not checked, so compare each value with the salt's solubility." if kind == "salt" else "wt% in the aqueous solution, up to the maximum of the correlation.")

with st.container(key="results"):
    if equilibriumTask:
        st.markdown('<h2>7. Hydrate phase equilibrium</h2>', unsafe_allow_html=True)
        problems = inputProblems()
        if problems:
            message(" · ".join(problems))
        else:
            showEquilibrium()
    else:
        st.markdown('<h2>4. Minimum inhibitor concentration</h2>', unsafe_allow_html=True)
        showMinimumConcentration()


# ---------------------------------------------------------------- equations, references, disclaimer

with st.container(key="method"):
    st.markdown('<h2 id="method">How it is calculated</h2>', unsafe_allow_html=True)
    st.markdown("**Fresh water: Klauda-Sandler model.** At equilibrium the fugacity of water is the same in the hydrate and in the liquid water or ice. The pressure or temperature is solved for structures I and II, and the more stable one is reported.")
    st.latex(r"f_w^{H} = f_w^{L\ \mathrm{or}\ I}, \qquad f_w^{H} = P_w^{\beta}\,\exp\!\left[\frac{V_w^{\beta}\,(P-P_w^{\beta})}{RT}\right]\exp\!\left[\frac{\Delta\mu_w}{RT}\right]")
    st.markdown("The guests lower the chemical potential of water through the fraction *θ* of each cage type *m* (with *ν* cages per water molecule) that guest *l* fills:")
    st.latex(r"\frac{\Delta\mu_w}{RT} = \sum_m \nu_m \ln\!\Big(1-\sum_l \theta_{ml}\Big), \qquad \theta_{ml} = \frac{C_{ml}\,f_l}{1+\sum_j C_{mj}\,f_j}")
    st.markdown("Guest fugacities *f* come from the Peng-Robinson-Stryjek-Vera equation of state, using the stable phase, and water activity from UNIFAC. Above the vapor pressure of a pure guest the phases are labeled L-H-L; for mixtures this label is approximate, because dew points are not calculated.")
    st.markdown("**Inhibitors: Hu-Lee-Sum correlation.** The fresh-water temperature *T*₀ is lowered to *T* (both in K) at the same pressure:")
    st.latex(r"T = \frac{T_0}{1 - \beta_{\mathrm{gas}}\,T_0 \ln a_w}, \qquad \ln a_w = \ln a_{w,\mathrm{salt}} + \sum_{k} \ln a_{w,\mathrm{OI},k}")
    st.markdown("Salts and organic inhibitors (OI) use the same form in the effective mole fraction *X*:")
    st.latex(r"\ln a_w = B_1 X + B_2 X^2 + B_3 X^3")
    coefficients = [("Salts", -1.06152, 3.25726, -37.2263)] + [(pretty(r[0]), r[2], r[3], 0) for r in core.inhibitorData]
    st.markdown('<table class="coef"><thead><tr><th>Species</th><th><i>B</i><sub>1</sub></th><th><i>B</i><sub>2</sub></th><th><i>B</i><sub>3</sub></th></tr></thead><tbody>'
                + "".join("<tr>" + "".join(f"<td>{str(v).replace('-', '−')}</td>" for v in row) + "</tr>" for row in coefficients) + "</tbody></table>", unsafe_allow_html=True)
    st.latex(r"X_{\mathrm{salt}} = \sum_{j}\sum_{i} \lvert z_{ij}\rvert\, \frac{n_{ij}}{\sum n_{ij} + n_{\mathrm{H_2O}}}, \qquad n_{ij} = \nu_{ij}\,\frac{w_j}{M_j}, \qquad n_{\mathrm{H_2O}} = \frac{100 - \sum_j w_j}{M_{\mathrm{H_2O}}}")
    st.latex(r"X_{\mathrm{OI},k} = \frac{n_{\mathrm{OI},k}}{\sum n_{ij} + n_{\mathrm{H_2O}} + \sum_{k} n_{\mathrm{OI},k}}, \qquad n_{\mathrm{OI},k} = \frac{w_k}{\left(1 - w_k/100\right) M_k}")
    st.markdown("""ZnCl₂ and ZnBr₂ inputs first pass through fitted conversion polynomials:""")
    st.latex(r"\begin{aligned} w_{\mathrm{ZnCl_2}}^{\mathrm{eff}} &= -7.9293\times10^{-5}\,w^3 + 0.0081614\,w^2 + 0.56761\,w \\ w_{\mathrm{ZnBr_2}}^{\mathrm{eff}} &= -5.5266\times10^{-4}\,w^3 + 0.037216\,w^2 + 0.2608\,w \end{aligned}")
    st.markdown('<h2 style="margin-top:28px">References</h2>', unsafe_allow_html=True)
    st.markdown("""**To cite this tool:** K. Kunneman and A. K. Sum, “p2f-hydratecalc: A web Python-based tool for the prediction of natural gas hydrate equilibrium and inhibition.” [doi:10.1016/j.softx.2025.102422](https://doi.org/10.1016/j.softx.2025.102422)

1. J. B. Klauda and S. I. Sandler, “A fugacity model for gas hydrate phase equilibria,” *Ind. Eng. Chem. Res.* **39** (2000). [doi:10.1021/ie000322b](https://doi.org/10.1021/ie000322b)
2. J. B. Klauda and S. I. Sandler, “Phase behavior of clathrate hydrates: a model for single and multiple gas component hydrates,” *Chem. Eng. Sci.* **58** (2003). [doi:10.1016/S0009-2509(02)00435-9](https://doi.org/10.1016/S0009-2509%2802%2900435-9)
3. Y. Hu, B. R. Lee and A. K. Sum, “Universal correlation for gas hydrates suppression temperature of inhibited systems: I. Single salts,” *AIChE Journal* **63**(11), 5111–5124 (2017). [doi:10.1002/aic.15846](https://doi.org/10.1002/aic.15846)
4. Y. Hu, B. R. Lee and A. K. Sum, “Universal correlation for gas hydrates suppression temperature of inhibited systems: II. Mixed salts and structure type,” *AIChE Journal* **64**(6), 2240–2250 (2018). [doi:10.1002/aic.16116](https://doi.org/10.1002/aic.16116)
5. Y. Hu, J.-H. Sa, B. R. Lee and A. K. Sum, “Universal correlation for gas hydrates suppression temperature of inhibited systems: III. Salts and organic inhibitors,” *AIChE Journal* **64**(11), 4097–4109 (2018). [doi:10.1002/aic.16369](https://doi.org/10.1002/aic.16369)

Source code: [github.com/amadeusum/P2F-HydrateCalc](https://github.com/amadeusum/P2F-HydrateCalc)""")

with st.container(key="foot"):
    st.markdown("""<p class="disc first"><b>Disclaimer:</b> The model and predictions have been tested and verified to be accurate based on extensive comparison with available literature data. However, this web app is provided as is and as available without any warranties of any kind, either express or implied, including, but not limited to, implied warranties of use, merchantability, fitness for a particular purpose, and non-infringement.</p>
<p class="disc">Developed by Karsten Kunneman in collaboration with Prof. Amadeu K. Sum at the Colorado School of Mines. Version 2 was developed with the assistance of Claude (Anthropic). ©2025, All Rights Reserved. Licensed under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</p>""", unsafe_allow_html=True)
