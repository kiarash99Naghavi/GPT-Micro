# GPT-Micro

**A large language paradigm for accelerated, inexpensive, and thermodynamics-consistent
discovery of constitutive models in manufacturing.**

<img width="1422" height="433" alt="image" src="https://github.com/user-attachments/assets/9312f89a-e003-400e-961f-39e9697985c3" />

GPT-Micro autonomously discovers **de-novo constitutive models** by integrating (i) LLM-driven
semantic knowledge extraction from the literature, (ii) enforcement of thermodynamics-based
conservation laws, and (iii) small high-fidelity datasets, with LLM-driven generation and
refinement of model hypotheses. This repository is the implementation of the
paper's nanowire-sintering case studies.

---

## Citation

This code accompanies the following paper. The included [`GPT-Micro.pdf`](GPT-Micro.pdf) is a
**preprint** of the work. **If you use this code, the method, or any derived
results, please cite our work:**

```bibtex
@article{dutta2026gpt,
  title={GPT-Micro: A large language paradigm for accelerated, inexpensive, and thermodynamics-consistent discovery of constitutive models in manufacturing},
  author={Dutta, Soumik and Khanghah, Kiarash Naghavi and Shree, Sania and McNeil, Logan and Feldhausen, Thomas and Xu, Hongyi and Malhotra, Rajiv},
  journal={arXiv preprint arXiv:2606.08238},
  year={2026}
}
```
The journal submission is under review.
---

## Method

Constitutive modeling relates process-imposed **material states** `S` (e.g. temperature `T`,
radius `R`, orientation `θ₀`) to fundamental **material properties** `P(S)` (e.g. diffusivity),
which in turn drive **microstructure attributes** `μ` (e.g. neck shrinkage `δ`, rotation `θ`)
through conservation-law functionals `f`:

```
μ = f( P(S), S )
```

Discovering `P(S)` is normally slow (human intuition) or data-hungry (ML). GPT-Micro replaces both
with an autonomous, data-thrifty, thermodynamics-consistent loop that discovers **both the
functional form and the coefficients** of `P(S)`.

### Two-stage workflow

**Stage 1 — State–microstructure model `M` (LLM hypothesis discovery).**
A Retrieval-Augmented-Generation (RAG) agent reads a corpus of legacy papers and extracts the
*qualitative* dependence of a microstructure attribute on the material states. An LLM proposes 50
analytical hypotheses `μ = L(S)`, whose coefficients are calibrated on a small high-fidelity
training set. Hypotheses are ranked by validation error and iteratively **refined** until the
validation R² crosses a user threshold (0.98).

**Stage 2 — Constitutive model `P(S)` (symbolic regression).**
The discovered `M` is combined with the conservation laws to *generate* a synthetic `(P, S)`
dataset — no extra high-fidelity data needed. **PySR** symbolic regression then discovers the
compact, thermodynamics-consistent analytical constitutive model `P(S)`.

### Working principle (schematic)

```mermaid
flowchart TB
    subgraph S1["Stage 1 — State–microstructure model  M : μ = L(S)"]
        U["User context keywords<br/>(process, material, states)"] --> RAG
        LIT[("Legacy scientific<br/>papers (corpus)")] --> RAG
        RAG["LLM + RAG agent<br/>knowledge extraction<br/>(embed → rerank → summarise)"] --> H0["Generate 50<br/>analytical hypotheses  μ = L(S)"]
        H0 --> CAL["Calibrate coefficients<br/>on high-fidelity training set"]
        CAL --> VAL{"Validation<br/>R² > threshold?"}
        VAL -- "No (high error)" --> REF["Hypothesis refinement<br/>(20 new hypotheses/round)"]
        REF --> CAL
        VAL -- "Yes" --> M["Final state–microstructure<br/>model  M : μ = M(S)"]
    end

    subgraph LAW["Thermodynamics-based conservation laws  (Eqs. 4–5)"]
        F["μ = M(S) = f( P(S), S )"]
    end

    subgraph S2["Stage 2 — Constitutive model  P(S)"]
        SYN["Synthetic (P, S) data<br/>(no extra hi-fi data)"] --> SR["Symbolic Regression<br/>(PySR)"]
        SR --> P["Constitutive model<br/>P(S): form + coefficients"]
    end

    M --> F
    F --> SYN
```



### Process testbed & discovered models

The testbed is **thermal sintering of printed metal nanowires**. Conservation of mass and angular
momentum at a nanowire junction give the shrinkage rate `δ̇` (Eq. 4) and rotation rate `θ̇` (Eq. 5),
driven by the effective diffusivity `D_eff(R,T,θ₀)` and effective torque `Γ_eff(R,T,θ₀)`.

| Symbol | Meaning | Role |
|---|---|---|
| `R, T, θ₀, t` | radius, temperature, initial angle, time | material states `S` |
| `δ` (shrinkage), `θ` (rotation) | neck evolution | microstructure attributes `μ` |
| `D_eff`, `Γ_eff` | effective diffusivity / rotational torque | material properties `P(S)` — **the discovery target** |

Discovered models (paper Section 3.1):

- **δ̇** (Eq. 6): `δ̇ = a₀ (1/R)^a₁ · T^a₂ · t^a₃ / (1 + a₃·θ₀)` — test R² = 0.992
- **θ̇** (Eq. 7): `θ̇ = b₀ (1/R)^b₁ · T^b₂ · log(t+1) + b₃·T·√θ₀ / R^b₄ + b₅·θ₀²·t·e^(−b₆/R)` — test R² = 0.987
- **D_eff** (Eq. 8): `D_eff = c₀ + c₁·√θ₀ / (−T·θ₀ + e^(c₂ − sin(sin R)))` — R² ≈ 0.81
- **Γ_eff** (Eq. 9): `Γ_eff = 10^(d₀·d₁^(θ₀)·e^(sin R) + d₂(R + T^d₃) − d₄) − d₅` — R² ≈ 0.95

---

## Codebase

```
GPTMicro_clean/
├── config.py                       # API keys (from env), physical constants, DoE ranges, search settings
├── requirements.txt
│
├── gptmicro/                       # Shared, reusable building blocks
│   ├── rag.py                      # Stage 1: LlamaParse + vector index + rerank + LLM knowledge extraction (Fig. 4)
│   ├── hypothesis.py               # Stage 1: hypothesis generation, curve_fit calibration, refinement loop (Fig. 5)
│   ├── plotting.py                 # MSE / R² bar charts across hypotheses
│   ├── physics.py                  # Stage 2: conservation-law forward model, back-solves D_eff & tau_eff (Eqs. 4–5)
│   └── symreg.py                   # Stage 2: experiment-wise split + PySR symbolic regression (Fig. 3l–m)
│
├── stage1_state_microstructure/    # ── CASE 1 & 2 ──
│   ├── discover_dtheta.py          # rotation-rate model  θ̇ = h₂(R,T,θ₀,t)   (Eq. 7)
│   └── discover_ddelta.py          # shrinkage-rate model δ̇ = h₁(R,T,θ₀,t)   (Eq. 6)
│
├── stage2_constitutive/            # ── CASE 3 & 4 ──
│   ├── symreg_D_eff.py             # effective-diffusivity constitutive model  (Eq. 8)
│   └── symreg_tau_eff.py           # effective-torque constitutive model       (Eq. 9)
│
├── notebooks/
│   └── GPT_Micro_full_pipeline.ipynb   # runs & displays the output of all four case studies
│
├── results/                        # committed text reports only (D_eff/tau_eff data files described, not stored)
│   ├── dtheta/  ·  ddelta/  ·  D_eff/  ·  tau_eff/
│
├── data/     README.md             # expected dataset schema (datasets provided on request)
└── papers/   README.md             # legacy PDF corpus (provided on request)
```

Each of the **four case studies** is a standalone `.py` script; the common logic (RAG, hypothesis
search, physics forward model, symbolic regression) lives in the shared `gptmicro/` package. The
two Stage-1 cases differ only in the target variable, the
generated function name, and the prompt wording; the two Stage-2 cases differ only in the
conservation law (Eq. 4 vs. 5) and the target property.

### Running it

```bash
pip install -r requirements.txt

# Create your local config from the template (config.py is git-ignored).
cp config.example.py config.py

# Secrets are read from the environment.
export OPENAI_API_KEY="sk-..."
export LLAMA_CLOUD_API_KEY="llx-..."

# Stage 1 — discover the state–microstructure models (needs CSVs + PDF corpus)
python stage1_state_microstructure/discover_dtheta.py
python stage1_state_microstructure/discover_ddelta.py

# Stage 2 — discover the constitutive models (needs R_with_x1_x2_x3.xlsx; PySR needs Julia)
python stage2_constitutive/symreg_D_eff.py
python stage2_constitutive/symreg_tau_eff.py
```

Or open **`notebooks/GPT_Micro_full_pipeline.ipynb`**, which connects all four modules and displays
each case's results. Where data or keys are missing, it displays the committed result reports
instead.

Results (text reports) for every case are under `results/<case>/`.

---

## Papers used

- The **legacy paper corpus** used for RAG knowledge extraction (~48 sintering papers) and the full
  reference list are catalogued in [`papers/README.md`](papers/README.md). The corpus PDFs are
  **provided on request** (this repository intentionally ships no PDFs).
- Key references: the PySR symbolic-regression engine; the nanowire-sintering experimental testbed
  and its human-driven constitutive model; and the MD studies of inter-nanowire rotation. See
  [`papers/README.md`](papers/README.md) for details.

---

## Data and PDFs

The **high-fidelity MD datasets** and the derived **CSV/Excel files** are hosted on Hugging Face:

> **📦 Download the dataset here: https://huggingface.co/datasets/Kiarash99/GPTMicro-Nanowire-Sintering**

Download the data from the link above and place the files into this repo's `data/` folder before
running the case studies. The Hugging Face folders map onto the files each script expects
(see [`data/README.md`](data/README.md) for the schema):

| Hugging Face folder | Put into | Used by |
|---|---|---|
| `nanowire_ddelta/*.csv` | `data/ddelta/` | `stage1_state_microstructure/discover_ddelta.py` |
| `nanowire_dtheta/*.csv` | `data/dtheta/` | `stage1_state_microstructure/discover_dtheta.py` |
| `D_eff_symbolic_regression/R_with_x1_x2_x3.xlsx` | `data/D_eff/` | `stage2_constitutive/symreg_D_eff.py` |
| `tau_eff_symbolic_regression/R_with_x1_x2_x3.xlsx` | `data/tau_eff/` | `stage2_constitutive/symreg_tau_eff.py` |
| `raw_md_trajectories/*.csv` | `data/raw/` | source MD trajectories (reference) |

Quick download with the Hugging Face CLI:

```bash
pip install -U huggingface_hub
hf download Kiarash99/GPTMicro-Nanowire-Sintering --repo-type dataset --local-dir data/
```

The **legacy PDF corpus** used for RAG is not included and is **provided on request**
(see [`papers/README.md`](papers/README.md)).

---

## Authors and attribution

Coded by the developers of GPT-Micro. Claude Opus was used to make the research code
production-ready; the scientific logic is unchanged.
