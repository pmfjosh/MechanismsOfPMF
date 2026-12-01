# Can we infer mechanisms governing PMF generation and partitioning from existing experimental data? A model-based identifiability analysis" https://doi.org/10.64898/2026.11.23.767962 
Code accompanying the publication:
> Ebeling J., Matuszyńska A. (2026). *Can we infer mechanisms governing PMF generation and partitioning from existing experimental data? A model-based identifiability analysis.* bioRxiv. https://doi.org/10.64898/2026.11.23.767962 

We extend a dynamic model of C3 photosynthesis to integrate membrane potential (Δψ), ΔpH, ion transport and the Calvin-Benson-Bassham cycle. The model is fitted jointly to non-photochemical quenching (NPQ), CO₂ assimilation and electrochromic shift (ECS) data from *Arabidopsis thaliana*. Parameter identifiability is assessed by profile likelihood, and Sobol' sensitivity analysis quantifies which parameters control the variance of the proton motive force (PMF).

## Repository structure

```
MechanismsOfPMF/
├── src/            # model definition and helper functions
├── data/           # experimental data (NPQ, CO2 assimilation, ECS)
├── main.ipynb/     # analysis notebooks
├── scripts/        # fitting, profile likelihood, Sobol' analysis, run all
├── results/        # generated output
├── figures/        # figures for the manuscript
├── pixi.toml       # environment definition
└── pixi.lock       # exact package versions

```
# Installation

The environment is managed with [pixi](https://pixi.sh).

```bash
git clone git@github.com:pmfjosh/MechanismsOfPMF.git
cd MechanismsOfPMF
pixi install
```

This installs all dependencies, including [mxlpy](https://github.com/Computational-Biology-Aachen/MxlPy) and `mxlbricks`, at the exact versions used in the paper.

## Usage

Reproduce the analysis in this order:

```bash
Fix me
```
Or in scripts use run_all to run all the scripts in default sequentially with automatic shutdown five minutes after last script finished. # Warning: Depending on the device and its capacity running all this may take several days
