# A Digital Twin of Non-Equilibrium Flow in a Strongly Interacting Fermi Gas

Research code and pretrained interactive digital twin accompanying **“A Digital Twin of Non-Equilibrium Flow in a Strongly Interacting Fermi Gas.”**


**Paper:** [Link to publication (coming soon)]

**Interactive digital twin:** https://digitaltwin.phys.ethz.ch


## Contents

- `training/`: neural ODE training implementation and associated utilities.
- `fermionic_digital_twin_tool/`: Streamlit application and inference engine.
- `fermionic_digital_twin_tool/artifacts/`: pretrained neural ODE, PCA model, fitted polynomial regressions, and manifest.

The pretrained application runs **without the original experimental images or CSV data**. The training scripts require separately supplied experimental data (images); we will likely be happy to provide those upon reasonable request (for now, those data are not distributed here), subject to agreement with our experimental collaborators.

## Requirements

Python **3.12.8** was used in the original `neural_ode_venv` environment. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The pinned versions reflect the research environment, including scikit-learn 1.7.2 used for the pickled regression objects. The `.pkl` files we include here contain fitted components of the digital twin (e.g. regression maps). They are required for the functionality of the interactive digital twin and should not be replaced with files from untrusted sources.

## Run the pretrained interactive application

From the repository root:

```bash
python -m streamlit run fermionic_digital_twin_tool/app.py
```

The application provides an Overview page introducing the experiment and digital twin, and an interactive Simulator page. The simulator accepts initial particle and entropy imbalances, channel width, and final evolution time, and visualizes predicted trajectories and PCA-reconstructed images. The default artifact directory is `fermionic_digital_twin_tool/artifacts/`. The application is also deployed as the interactive website linked above.

## Pretrained model

The provided [`manifest.json`](fermionic_digital_twin_tool/artifacts/manifest.json) specifies configuration details for the trained digital twin, including the number of PCA components (15), the complexity of the selected neural ODE (one hidden layer of width 64 and ReLU activation), the use of a weighted loss function (see paper for more details on this), and the selection of the experimental dataset used to train the digital twin. The training configuration specifies 15,000 epochs. The two polynomial regression maps are cubic, with ranks 109 (PCA-to-physics) and 8 (physics-to-PCA). The empirical channel-width range is 0.36–18 μm, and the empirical evolution-time range is 0–1.5 s. Predictions outside these ranges involve extrapolation.




## Training

The `training/` directory contains the scripts used to train the neural ODE. The default hyperparameters in `training/run_training.py` correspond to the configuration of the trained neural ODE included in this repository, as documented in `fermionic_digital_twin_tool/artifacts/manifest.json`.

From the repository root, training can be started with:

```bash
python training/run_training.py
```

**Important:** Training requires the original experimental dataset at the paths configured in `training/run_training.py`. This repository does **not** include the raw experimental data, so the training command cannot run without separately obtaining those inputs. The data is available upon reasonable request (subject to agreement from our experimental collaborators), as stated earlier.

Running the training script starts a new training run; it does not load or necessarily reproduce the exact saved weights distributed with the digital twin.

**The interactive digital twin does not require the original experimental dataset.** It uses the trained neural ODE and fitted transformations provided in `fermionic_digital_twin_tool/artifacts/`. You are free to test this out by following the instructions under "Run the pretrained interactive application" above, or by playing with the tool on the website.


## Data availability

The raw experimental data and private analysis (e.g., plotting) scripts are not included in this repository. The trained model and inference assets are provided so that the digital twin can be explored without access to the original dataset. Experimental data may be made available upon reasonable scientific request, subject to agreement with the experimental collaborators.

## Release notes (TO BE DELETED ONCE EVERYTHING IS FINALIZED)

DELETE ONCE EVERYTHING IS FINALIZED: The application contains a placeholder for the publication link; update this when the paper URL is available. Choose a license and obtain collaborator approval before making the repository public. No license has been selected or granted by this package.
