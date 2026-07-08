"""GPT-Micro: shared building blocks for autonomous constitutive-model discovery.

The package factors the four case studies (dtheta, ddelta, D_eff, tau_eff) into
reusable components that mirror the paper's methodology (Figs. 3-5):

* :mod:`gptmicro.rag`         - autonomous knowledge extraction from literature
* :mod:`gptmicro.hypothesis`  - LLM hypothesis generation, calibration, refinement
* :mod:`gptmicro.plotting`    - performance-metric bar charts across hypotheses
* :mod:`gptmicro.physics`     - conservation-law forward model (Eqs. 4-5)
* :mod:`gptmicro.symreg`      - PySR symbolic regression for the constitutive model
"""

__all__ = ["rag", "hypothesis", "plotting", "physics", "symreg"]
