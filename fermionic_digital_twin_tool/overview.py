import streamlit as st
from pathlib import Path

from prediction_player import show_prediction_player


# ------------------------------------------------------------
# File paths
# ------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

SETUP_GIF = APP_DIR / "assets" / "two_terminal_setup.gif"

PREDICTION_GIF = APP_DIR / "assets" / "model_prediction.gif"

TRAJECTORY_IMAGE = APP_DIR / "assets" / "overview_trajectory.png"


# ------------------------------------------------------------
# Page styling
# ------------------------------------------------------------

st.html("""
<style>
    [data-testid="stMainBlockContainer"] {
        padding-top: 2rem !important;
    }
</style>
""")


# ------------------------------------------------------------
# Introduction
# ------------------------------------------------------------

st.title("A Digital Twin of Quantum Transport")

st.caption(
    "An interactive companion to the study "
    "*A Digital Twin of Non-Equilibrium Flow in a "
    "Strongly Interacting Fermi Gas*."
)

st.write(
    "Explore non-equilibrium transport in a strongly "
    "interacting (unitary) ultracold Fermi gas. Trained on experimental "
    "images from an analog quantum simulator, this digital "
    "twin learns to predict the evolution of the gas, allowing "
    "you to explore both reconstructed images and "
    "the corresponding particle and entropy transport dynamics."
)

if st.button(
    "Explore the Simulator",
    type="primary",
):
    st.switch_page("simulator_page.py")

st.divider()


# ------------------------------------------------------------
# Physical experiment
# ------------------------------------------------------------

st.header("The Physical Experiment")

text_col, image_col = st.columns(
    [1.1, 1],
    gap="large",
)

with text_col:

    st.markdown("### A two-terminal quantum gas")

    st.write(
        "The digital twin is based on the quantum transport experiment "
        "reported by Fabritius et al. in "
        "[*Irreversible entropy transport enhanced by fermionic "
        "superfluidity*](https://doi.org/10.1038/s41567-024-02483-3), "
        "published in Nature Physics (2024)."
    )

    st.write(
        "In this experiment, a strongly interacting (unitary) Fermi gas "
        "is prepared in two reservoirs connected by a channel of "
        "tunable width. Initial imbalances in particle number and "
        "entropy drive the system out of equilibrium, allowing "
        "transport between the reservoirs to be studied."
    )

    st.write(
        "A striking result of the experiment is that superfluidity "
        "can counterintuitively enhance entropy transport. "
        "The digital twin learns from the experimental snapshots "
        "to predict the subsequent dynamics for different initial "
        "conditions and channel widths."
    )

with image_col:

    if SETUP_GIF.exists():

        st.image(
            str(SETUP_GIF),
            width="stretch",
        )

        st.caption(
            "Formation of the two-terminal experimental setup."
        )

    else:

        st.info(
            "Experimental setup animation will appear here."
        )


st.divider()


# ------------------------------------------------------------
# Digital twin explanation
# ------------------------------------------------------------

st.header("The Digital Twin")

st.write(
    "Rather than learning only the evolution of a few macroscopic "
    "observables, the digital twin learns the dynamics of the "
    "quantum gas from experimental snapshots."
)

st.write(
    "The images are represented in a lower-dimensional space "
    "using principal component analysis (PCA). A neural ordinary "
    "differential equation (neural ODE) then models the evolution "
    "in this reduced representation. The experimental images can "
    "then be reconstructed at different times from the predicted "
    "latent dynamics."
)

st.write(
    "From these predicted dynamics, we can also explore the "
    "evolution of thermodynamic observables such as particle "
    "and entropy imbalances. The interactive simulator therefore "
    "connects trajectories in observable phase space with "
    "the corresponding reconstructed quantum gas images."
)

st.write(
    "Using experimental data from 705 transport experiments, "
    "the digital twin learns to reproduce key features of the "
    "observed dynamics and predicts the evolution of experiments "
    "held out from training. Its predictions also capture features "
    "of the channel-width dependence of transport, including "
    "non-equilibrium steady-state behavior."
)


if PREDICTION_GIF.exists() and TRAJECTORY_IMAGE.exists():

    st.markdown("**Example: A digital twin prediction**")

    st.caption(
    "Two views of the same predicted evolution: reconstructed "
    "quantum gas images and the corresponding trajectory "
    "in observable phase space."
)

    st.caption(
        "Initial imbalances: ΔN₀/N = −0.100, "
        "ΔS₀/(NkB) = 0.500 · "
        "Channel width: 6 µm · "
        "Evolution time: 1.00 s."
    )

    image_col, trajectory_col = st.columns(
        [1.1, 1],
        gap="large",
    )

    with image_col:

        st.markdown("**Predicted quantum gas images**")

        show_prediction_player(
            PREDICTION_GIF,
            final_time_s=1.0,
            playback_ms=3000,
        )

    with trajectory_col:

        st.markdown("**Predicted observable trajectory**")

        left_space, plot_space, right_space = st.columns(
            [0.075, 0.85, 0.075],
            gap="small",
        )

        with plot_space:
            st.image(
                str(TRAJECTORY_IMAGE),
                width="stretch",
            )

st.divider()


# ------------------------------------------------------------
# Interactive simulator
# ------------------------------------------------------------

st.header("Explore the Dynamics")

st.write(
    "In the interactive simulator, you can choose initial particle "
    "and entropy imbalances, set the channel width and evolution "
    "time, and observe the predicted evolution of the quantum gas "
    "through both reconstructed images and trajectories "
    "in thermodynamic phase space."
)

st.write(
    "You can also run several experiments, compare their "
    "trajectories, and explore reconstructed quantum gas images."
)

if st.button(
    "Open Interactive Simulator",
    type="primary",
    key="open_simulator_bottom",
):
    st.switch_page("simulator_page.py")


# ------------------------------------------------------------
# Research context
# ------------------------------------------------------------

st.divider()

st.header("Research and Further Information")

st.write(
    "This interactive digital twin accompanies the research "
    "project *A Digital Twin of Non-Equilibrium Flow in a "
    "Strongly Interacting Fermi Gas*."
)

st.markdown("**Original experimental study**")

st.markdown(
    "P. Fabritius, J. Mohan, M. Talebi, S. Wili, W. Zwerger, "
    "M.-Z. Huang, and T. Esslinger, "
    "[*Irreversible entropy transport enhanced by fermionic "
    "superfluidity*](https://doi.org/10.1038/s41567-024-02483-3), "
    "*Nature Physics* **20**, 1091–1096 (2024)."
)

st.markdown("**Digital twin study**")

st.write(
    "*A Digital Twin of Non-Equilibrium Flow in a "
    "Strongly Interacting Fermi Gas* (manuscript in preparation)."
)
