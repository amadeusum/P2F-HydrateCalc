A Web Python-Based Tool for the Prediction of Natural Gas Hydrates Equilibrium and Inhibition.
Original version developed by Karsten Kunneman in collaboration with Prof. Amadeu K. Sum at the Colorado School of Mines.
Version 2 was developed with the assistance of Claude (Anthropic).

Version 2.0.0 - 12/30/2026

This tool is designed to determine the equilibrium conditions for a given single- or multiple-component
hydrate system, including systems in the presence of inhibitors (alcohols, glycols, and salts). 
Additional functionality is available to estimate the concentrations of a given inhibitor required to 
reduce the equilibrium temperature at a given pressure.

The calculation library is included in this repository in the folder p2f_HydrateCalcLib. It replaces version
0.1.0.9 of the package of the same name on PyPI, which does not have the corrections listed in Changelog.txt.

To run it on your own computer (Python 3.9 to 3.12):
    pip install -r requirements.txt
    streamlit run app.py

This tool is based primarily on the following models:
 - Phase behavior of clathrate hydrates: a model for single and multiple gas component hydrates
   by J. B. Klauda and S. I. Sandler [doi: 10.1016/S0009-2509(02)00435-9]
 - Universal correlation for gas hydrates suppression temperature of inhibited systems: III. salts and 
   organic inhibitors by Y. Hu, J.-H. Sa, B. R. Lee, and A. K. Sum [doi: 10.1002/aic.16369]

To cite this tool, please cite:
K. Kunneman, A. K. Sum, "p2f-hydratecalc: A Web Python-Based Tool for the Prediction of Natural Gas Hydrate
Equilibrium and Inhibition," SoftwareX, 32, 102422 (2025). [doi: 10.1016/j.softx.2025.102422]

For Questions, Suggestions, or Bug Reports, please contact Prof. Amadeu K. Sum: asum@mines.edu

Disclaimer:
The model and predictions have been tested and verified to be accurate based on extensive comparison with 
available literature data. However, this web app is provided "as is" and "as available" without any 
warranties of any kind, either express or implied, including, but not limited to, implied warranties of 
use, merchantability, fitness for a particular purpose, and non-infringement.

©2026, All Rights Reserved
Full source code available at https://github.com/amadeusum/P2F-HydrateCalc
This work is licensed under the Creative Commons Attribution-ShareAlike 4.0 International License.
To view a copy of this license, visit https://creativecommons.org/licenses/by-sa/4.0/.