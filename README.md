# A digital twin of non-equilibrium flow in a strongly interacting Fermi gas

Research code and pretrained interactive digital twin accompanying **“A digital twin of non-equilibrium flow in a strongly interacting Fermi gas.”**


**Paper:** [arXiv:2612.04514](https://arxiv.org/abs/2612.04514)

**Interactive digital twin:** https://digitaltwin.phys.ethz.ch


## Contents

- `training/`: neural ODE training implementation, polynomial regression fitting, and associated utilities.
- `fermionic_digital_twin_tool/`: Streamlit application and inference engine.
- `fermionic_digital_twin_tool/artifacts/`: pretrained (i.e. already-trained) neural ODE, PCA model, fitted polynomial regressions, and manifest.
- `Carrasquilla_Esslinger_Colab/`: original experimental images and associated CSV data.
    - `Juan_Data_Raw/`: experimental PNG images for spin 1.
    - `Juan_Data_Raw/spin_2/`: experimental PNG images for spin 2.
    - `Juan_Data_image_parameters.csv`: experimental parameters and measured physical observables.

The pretrained application runs **without the original experimental images or CSV data**. Training the neural ODE requires the original experimental images, while fitting the polynomial regression maps additionally requires the associated CSV data. Both are provided in this repository.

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

The provided [`manifest.json`](fermionic_digital_twin_tool/artifacts/manifest.json) specifies configuration details for the trained digital twin, including the number of PCA components (15), the complexity of the selected neural ODE (one hidden layer of width 64 and ReLU activation), the use of a weighted loss function (see paper for more details on this), and the selection of the experimental dataset used to train the digital twin. The training configuration specifies 15,000 epochs. The two polynomial regression maps are cubic and are fitted using truncated singular value decomposition of the centered polynomial design matrices, retaining ranks 109 (PCA-to-physics) and 8 (physics-to-PCA). The empirical channel-width range is 0.36–18 μm, and the empirical evolution-time range is 0–1.5 s. Predictions outside these ranges involve extrapolation.




## Neural ODE training

The `training/` directory contains the scripts used to train the neural ODE. The default hyperparameters in `training/run_training.py` correspond to the configuration of the trained neural ODE included in this repository, as documented in `fermionic_digital_twin_tool/artifacts/manifest.json`.

From the repository root, training can be started with:

```bash
python training/run_training.py
```

The original experimental images are provided in `Carrasquilla_Esslinger_Colab/Juan_Data_Raw/`. The default data paths in `training/run_training.py` correspond to the directory structure of this repository, so no additional data downloads or path modifications are necessary.

Running the training script starts a new training run; it does not load or necessarily reproduce the exact saved weights distributed with the digital twin.

**The interactive digital twin does not require the original experimental dataset.** It uses the trained neural ODE and fitted transformations provided in `fermionic_digital_twin_tool/artifacts/`. You are free to test this out by following the instructions under "Run the pretrained interactive application" above, or by playing with the tool on the website.

## Fitting the polynomial regression maps

The forward (PCA-to-physics) and inverse (physics-to-PCA) polynomial regression maps can be fitted using `training/fit_regression_maps.py`. This requires the original experimental images, the associated CSV data, and a fitted PCA model. It does not require retraining the neural ODE.

From the repository root, run:

```bash
python -m training.fit_regression_maps
```

By default, the script uses the fitted PCA model provided in `fermionic_digital_twin_tool/artifacts/` and the regression settings specified in [`manifest.json`](fermionic_digital_twin_tool/artifacts/manifest.json).

To additionally compare the predictions of the newly fitted regression maps with those of the original maps provided in this repository, run:

```bash
python -m training.fit_regression_maps --compare-to-published
```

This procedure was tested using the original experimental dataset and the provided PCA model, yielding identical predictions to those of the original regression maps on all 13,847 matched experimental snapshots, for both the forward and inverse maps.

The newly fitted regression maps are saved in `refitted_regression_maps/`, without overwriting the original artifacts. When repeating the fitting procedure, specify a new output directory using `--output-dir` or remove the previously generated output files.

To fit regression maps associated with a newly trained neural ODE using the same preprocessing configuration, specify the corresponding fitted PCA model:

```bash
python -m training.fit_regression_maps --pca-model /path/to/pca_model.pkl
```

The paths to the experimental images and CSV data can also be specified using the `--image-dir` and `--csv-path` arguments, respectively.

To use newly fitted regression maps in the interactive application, they must be placed in `fermionic_digital_twin_tool/artifacts/` alongside the corresponding fitted PCA model, trained neural ODE, and manifest. The PCA model, neural ODE, regression maps, and configuration must be mutually consistent.

**No regression fitting is necessary to run the pretrained interactive digital twin**, as all fitted components are already provided in this repository.


## Data availability

The original experimental dataset used to construct the digital twin is provided in [`Carrasquilla_Esslinger_Colab/`](Carrasquilla_Esslinger_Colab/). It contains 13,847 experimental PNG images for each of the two spin components (27,694 images in total), together with the associated CSV data.

Due to GitHub's directory display limit, not all experimental images are visible when browsing the repository online. The complete dataset is included when cloning the repository or downloading it as a ZIP archive.

The trained neural ODE, fitted PCA model, and fitted polynomial regression maps are also provided, allowing the digital twin to be explored without retraining the model or accessing the original experimental data.

Additional analysis and plotting scripts used to generate the figures in the manuscript are available upon reasonable request.

## License

The original research software and pretrained model artifacts in this repository are licensed under the MIT License (see [LICENSE](LICENSE)).

The experimental images and associated CSV data are licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license (see [data license](Carrasquilla_Esslinger_Colab/LICENSE)).

Third-party materials remain subject to their respective licenses.
