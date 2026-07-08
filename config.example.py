"""Central configuration for the GPT-Micro pipeline.

Template file. Copy this to config.py before running (config.py is git-ignored):

    cp config.example.py config.py

Secrets are read from environment variables. Set them before running any stage:

    export OPENAI_API_KEY="sk-..."
    export LLAMA_CLOUD_API_KEY="llx-..."

Physical constants and process design-of-experiment ranges are also defined here.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Credentials (read from the environment)
# --------------------------------------------------------------------------- #
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLAMA_CLOUD_API_KEY = os.environ.get("LLAMA_CLOUD_API_KEY", "")

# Models used by the LLM + RAG agent (see paper, Section 2.4).
LLM_MODEL = os.environ.get("GPTMICRO_LLM_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("GPTMICRO_EMBED_MODEL", "text-embedding-3-small")
RERANK_MODEL = os.environ.get("GPTMICRO_RERANK_MODEL", "BAAI/bge-reranker-large")
RERANK_TOP_N = 15

# --------------------------------------------------------------------------- #
# Repository paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GPTMICRO_DATA_DIR", ROOT_DIR / "data"))
PDF_CORPUS_DIR = Path(os.environ.get("GPTMICRO_PDF_DIR", ROOT_DIR / "papers"))
RESULTS_DIR = ROOT_DIR / "results"

# --------------------------------------------------------------------------- #
# Hypothesis-search settings 
# --------------------------------------------------------------------------- #
N_INITIAL_HYPOTHESES = 50      # Fig. 5d: initial set of 50 hypotheses
N_REFINED_HYPOTHESES = 20      # Fig. 5m: 20 new hypotheses per refinement round
N_TOP_HYPOTHESES = 20          # Fig. 5h: best 20 calibrated hypotheses kept
R2_THRESHOLD = 0.98            # Fig. 5i: user-defined success threshold (Section 2.5.4)
MAX_REFINEMENT_ROUNDS = 3000   # safety cap on the refinement loop
CURVE_FIT_MAXFEV = 5000

# --------------------------------------------------------------------------- #
# Physical constants for the constitutive laws 
# --------------------------------------------------------------------------- #
OMEGA = 10.3e21        # atomic volume Omega [nm^3/mol]
GAMMA_S = 1e8          # specific surface energy gamma_s [J/nm^2]
PHI = 45               # dihedral angle psi [degrees]
K_BOLTZMANN = 1.380649e-5   # Boltzmann constant k [J/K] (nm-scaled units)
ETA_C = 1e-3           # drag coefficient eta_c [kg nm^-2 s]

# --------------------------------------------------------------------------- #
# Design of experiments for synthetic P-S data generation (Section 2.5.4)
# R in [7.5, 12.5] nm, T in [400, 800] K, theta0 in [0, 60] deg.
# --------------------------------------------------------------------------- #
RADIUS_VALUES = [7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]  # nm
TEMPERATURE_VALUES = [400, 450, 500, 550, 600, 650, 700, 750, 800]  # K
ANGLE_VALUES = [0, 15, 30, 45, 60]  # degrees
TIME_STEPS = list(range(0, 1001, 25))  # picoseconds
DELTA0_INITIAL = 0.1  # initial neck size delta_0 [nm]


def require_openai_key() -> str:
    """Return the OpenAI key or raise a helpful error if it is missing."""
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it before running the LLM stages:\n"
            '    export OPENAI_API_KEY="sk-..."'
        )
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    return OPENAI_API_KEY
