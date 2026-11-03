# Building a Digital Twin of an Analog Unitary Fermi Gas Quantum Simulator

Research code and pretrained interactive digital twin accompanying **“Building a Digital Twin of an Analog Unitary Fermi Gas Quantum Simulator.”**

Interactive project website: https://digitaltwin.phys.ethz.ch

## Contents

- `training/`: neural ODE training implementation and associated utilities.
- `fermionic_digital_twin_tool/`: Streamlit application and inference engine.
- `fermionic_digital_twin_tool/artifacts/`: pretrained neural ODE, PCA model, fitted polynomial regressions, and manifest.

The pretrained application runs **without the original experimental images or CSV data**. The training scripts require separately supplied experimental data (images); we are happy to provide those upon reasonable request (for now, those data are not distributed here).

## Requirements

Python **3.12.8** was used in the original `neural_ode_venv` environment. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The pinned versions reflect the research environment, including scikit-learn 1.7.2 used for the pickled regression objects. The `.pkl` files we include here contain fitted components of the digital twin (e.g. regression maps). They are required to run the pretrained model and should not be replaced with files from untrusted sources.

## Run the pretrained interactive application

From the repository root:

```bash
python -m streamlit run fermionic_digital_twin_tool/app.py
```

The application accepts initial particle and entropy imbalances, channel width, and final evolution time, and visualizes predicted trajectories and PCA-reconstructed images. The default loaded artifact directory is `fermionic_digital_twin_tool/artifacts/`. The application is also deployed as the interactive website linked above.

## Pretrained model

The provided `manifest.json` specifies configuration details for the trained digital twin, including the number of PCA components (15), the complexity of the selected neural ODE (one hidden layer of width 64 and ReLU activation), the use of a weighted loss function (see paper for more details on this), and the selection of the experimental dataset used to train the digital twin. The training configuration specifies 15,000 epochs. The two polynomial regression maps are cubic, with ranks 109 (PCA-to-physics) and 8 (physics-to-PCA). The empirical channel-width range is 0.36–18 μm, and the empirical evolution-time range is 0–1.5 s. Predictions outside these ranges involve extrapolation.

## Training code

The `training/` directory contains the training scripts. From the repository root:

```bash
python training/run_training.py
```

**Important:** training requires the external experimental dataset in the paths configured in `training/run_training.py`. This repository does **not** ship the raw data, and the training command is not meant to work without those separately obtained inputs. Pretrained inference does not use these data.

## Data availability

The raw experimental data and private analysis/artifact-preparation scripts are not included. The model and inference assets are provided so that the trained digital twin can be explored without access to the original dataset. Data access and reuse are subject to separate arrangements with the experimental collaborators.

## Release notes

The application contains a placeholder for the publication link; update this when the paper URL is available. Choose a license and obtain collaborator approval before making the repository public. No license has been selected or granted by this package.
