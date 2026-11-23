"""
Fermionic Quantum Gas Digital Twin
Interactive prototype V0

Run from the research project directory:

    streamlit run fermionic_digital_twin/app.py
"""

import sys
from pathlib import Path

import io
import base64
import json
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
#from streamlit_plotly_events import plotly_events

from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps



# ------------------------------------------------------------
# Import our existing simulation engine
# ------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from simulation_engine import DigitalTwinSimulator
from phase_plot_component import phase_plot


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------



#st.html("""
#<style>
#    [data-testid="stMainBlockContainer"] {
#        padding-top: 1.9rem !important;
#    }
#</style>
#""")

st.html("""
<style>
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.9rem !important;
    }
</style>
""")

st.title("Fermionic Quantum Gas Digital Twin")


#st.markdown(
#    """
#    Explore synthetic transport experiments in a strongly
#    interacting fermionic quantum gas.
#
#    Choose the initial thermodynamic imbalances, the channel
#    width, and the evolution time. The trained neural ODE
#    predicts the subsequent dynamics.
#    """
#)

#st.markdown(
#    "Choose the initial thermodynamic imbalances, channel width, "
#    "and evolution time. The trained neural ODE predicts "
#    "the resulting dynamics."
#)

#st.markdown(
#    "This interactive digital twin accompanies the study "
#    "*Building a Digital Twin of a Fermionic Quantum Gas Simulator* "
#    "([link to paper](https://example.com/paper)). "
#    "Choose the initial thermodynamic imbalances, channel width, "
#    "and evolution time to explore the dynamics predicted by "
#    "the trained neural ODE."
#)

st.markdown(
    "Explore particle and entropy transport in a strongly interacting "
    "Fermi gas using a trained neural ODE. "
    "Choose the initial thermodynamic imbalances, channel width, "
    "and evolution time to predict the subsequent dynamics."
)


# ------------------------------------------------------------
# Load the simulator only once
# ------------------------------------------------------------

@st.cache_resource
def load_simulator():
    return DigitalTwinSimulator()

# ------------------------------------------------------------
# Reconstruct animated density images from PCA trajectories
# ------------------------------------------------------------
def make_cloud_gif(simulator, result, playback_ms=1500):
    latent = np.asarray(
        result["latent_trajectory"],
        dtype=np.float64,
    )

    if simulator.pca_state_scaler is not None:
        latent = simulator.pca_state_scaler.inverse_transform(
            latent
        )

    images_flat = simulator.pca.inverse_transform(latent)

    # Cropped image dimensions used in the PCA analysis:
    # (76 - 30 - 30) x (240 - 77 - 77).
    image_height = 16
    image_width = 86

    if images_flat.shape[1] != image_height * image_width:
        raise ValueError(
            "Unexpected PCA reconstruction dimensions: "
            f"{images_flat.shape[1]} pixels."
        )

    images = images_flat.reshape(
        -1, image_height, image_width
    )

    if not np.all(np.isfinite(images)):
        raise ValueError(
            "Reconstructed images contain non-finite values."
        )

    # Fixed intensity scale across the experiment.
    lower = float(np.min(images))
    upper = float(np.max(images))

    if upper > lower:
        normalized = (images - lower) / (upper - lower)
    else:
        normalized = np.zeros_like(images)

    # Use approximately 30 frames for the 1.5-second preview.
    frame_indices = np.unique(
        np.linspace(
            0,
            len(images) - 1,
            min(30, len(images)),
            dtype=int,
        )
    )

    frames = []

    for index in frame_indices:
        rgb = (
            colormaps["viridis"](normalized[index])[..., :3]
            * 255
        ).astype(np.uint8)

        frame = Image.fromarray(rgb, mode="RGB")

        frame = frame.resize(
            (image_width * 4, image_height * 4),
            resample=Image.Resampling.NEAREST,
        )

        # Add a changing simulated-time label below the image.
        simulated_time = float(result["times"][index])

        label_height = 32

        labeled_frame = Image.new(
            "RGB",
            (frame.width, frame.height + label_height),
            color="white",
        )

        labeled_frame.paste(frame, (0, 0))

        draw = ImageDraw.Draw(labeled_frame)

        font = ImageFont.load_default(size=16)

        draw.text(
            (frame.width // 2, frame.height + label_height // 2),
            f"Simulated time: {simulated_time:.2f} s",
            fill="black",
            font=font,
            anchor="mm",
        )

        frames.append(labeled_frame)

    buffer = io.BytesIO()

    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=max(20, round(playback_ms / len(frames))),
        loop=0,
        optimize=False,
    )

    return buffer.getvalue()

def make_cloud_frames(simulator, result):
    latent = np.asarray(
        result["latent_trajectory"],
        dtype=np.float64,
    )

    if simulator.pca_state_scaler is not None:
        latent = simulator.pca_state_scaler.inverse_transform(latent)

    images_flat = simulator.pca.inverse_transform(latent)

    image_height = 16
    image_width = 86

    if images_flat.shape[1] != image_height * image_width:
        raise ValueError("Unexpected PCA reconstruction dimensions.")

    images = images_flat.reshape(-1, image_height, image_width)

    if not np.all(np.isfinite(images)):
        raise ValueError("Reconstructed images contain non-finite values.")

    times = np.asarray(result["times"], dtype=float)

    frame_indices = np.unique(
        np.linspace(
            0,
            len(images) - 1,
            min(60, len(images)),
            dtype=int,
        )
    )

    # Preserve reconstructed intensities so that all selected
    # experiments can use the same color scale.
    return {
        "times": times[frame_indices].tolist(),
        "images": images[frame_indices],
    }

cloud_comparison_widget = st.components.v2.component(
    name="fermionic_cloud_comparison",
    html="""
        <div id="cloud-comparison"></div>
    """,
    js=r"""
export default function(component) {
    const { parentElement, data, setTriggerValue } = component;
    const root = parentElement.querySelector("#cloud-comparison");

    const runs = data.runs || [];
    if (!runs.length) return;

    const activeRuns = runs.filter(
        run => run.frames.length > 0 && run.times.length > 0
    );

    if (!activeRuns.length) return;

    const durationMs = 2000;

    const endTime = Math.min(
        ...activeRuns.map(
            run => run.times[run.times.length - 1]
        )
    );

    root.innerHTML = "";

    const container = document.createElement("div");
    container.style.cssText = `
        display:flex;
        flex-direction:column;
        gap:6px;
        width:100%;
        font-family:inherit;
    `;

    const displays = [];

    for (const run of runs) {
        const section = document.createElement("div");
        section.style.cssText = `
            display:flex;
            flex-direction:column;
            gap:2px;
            margin-bottom:5px;
        `;

        const header = document.createElement("div");
        header.style.cssText = `
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:8px;
        `;

        const heading = document.createElement("div");
        heading.textContent = run.heading;
        heading.style.cssText = `
            font-size:13px;
            font-weight:600;
            flex-shrink:0;
        `;

        header.appendChild(heading);

        if (run.slot === 2 || run.slot === 3) {
            const slot = run.slot === 2 ? "a" : "b";

            const select = document.createElement("select");
            select.setAttribute(
                "aria-label",
                run.slot === 2 ? "Comparison A run" : "Comparison B run"
            );

            select.style.cssText = `
                width:58%;
                min-width:0;
                padding:5px 6px;
                border:1px solid #d1d5db;
                border-radius:6px;
                background:#f3f4f6;
                color:#333;
                font:inherit;
                font-size:12px;
                cursor:pointer;
            `;

            const emptyOption = document.createElement("option");
            emptyOption.value = "";
            emptyOption.textContent = "None";
            select.appendChild(emptyOption);

            const otherSelected =
                slot === "a" ? data.selected_b : data.selected_a;

            for (const option of data.options || []) {
                if (option.id === otherSelected) continue;

                const item = document.createElement("option");
                item.value = String(option.id);
                item.textContent = option.label;
                select.appendChild(item);
            }

            const selectedId =
                slot === "a" ? data.selected_a : data.selected_b;

            select.value = selectedId == null ? "" : String(selectedId);
            select.title =
                select.selectedOptions[0]?.textContent || "Select experiment";

            select.onchange = () => {
                setTriggerValue("selection", {
                    slot: slot,
                    run_id: select.value ? Number(select.value) : null,
                });
            };

            header.appendChild(select);
        }

        const details = document.createElement("div");
        details.textContent = run.details;
        details.style.cssText = `
            font-size:11px;
            color:#777;
        `;

        const initialDetails = document.createElement("div");
        initialDetails.innerHTML = run.initial_details || "";
        initialDetails.style.cssText = `
            font-size:11px;
            color:#777;
            line-height:1.35;
        `;

        const image = document.createElement("img");

        if (run.frames.length > 0) {
            image.src = run.frames[0];
        }
        image.style.cssText = `
            width:100%;
            height:auto;
            display:block;
            image-rendering:pixelated;
            background:#24103f;
        `;

        const timeLabel = document.createElement("div");
        timeLabel.style.cssText = `
            text-align:right;
            font-size:10px;
            color:#777;
        `;

        section.appendChild(header);

        if (run.frames.length > 0) {
            section.append(details, image, initialDetails, timeLabel);
        } else {
            const placeholder = document.createElement("div");
            placeholder.textContent = "No experiment selected";
            placeholder.style.cssText = `
                padding:9px 0;
                color:#888;
                font-size:11px;
                font-style:italic;
            `;
            section.appendChild(placeholder);
        }

        container.appendChild(section);

        // Begin loading the remaining frames.
        for (const src of run.frames) {
            const preload = new Image();
            preload.src = src;
        }

        if (run.frames.length > 0) {
            displays.push({run, image, timeLabel, lastIndex:-1});
        }
    }

    const controls = document.createElement("div");
    controls.style.cssText = `
        display:flex;
        flex-direction:column;
        gap:8px;
        margin-top:4px;
    `;

    const playButton = document.createElement("button");
    playButton.textContent = "Pause";
    playButton.type = "button";
    playButton.style.cssText = `
        padding:6px 12px;
        border:1px solid #ccc;
        border-radius:6px;
        background:white;
        color:#333;
        cursor:pointer;
        align-self:flex-start;
    `;

    const sharedLabel = document.createElement("div");
    sharedLabel.style.fontSize = "12px";

    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = "0";
    slider.max = String(endTime);
    slider.step = "any";
    slider.value = "0";
    slider.disabled = true;
    slider.style.width = "100%";

    const comparisonNote = document.createElement("div");

    comparisonNote.style.cssText = `
        font-size:11px;
        color:#777;
        line-height:1.4;
    `;

    comparisonNote.textContent =
        `Shared time range: 0–${endTime.toFixed(2)} s ` +
        `(set by the minimum final time of the displayed experiments). ` +
        `To extend it, run and select experiments with longer evolution times.`;

    controls.append(
        playButton,
        sharedLabel,
        slider,
        comparisonNote
    );
    container.appendChild(controls);
    root.appendChild(container);

    let playing = true;
    let simulatedTime = 0;
    let lastTimestamp = null;
    let animationId = null;
    let disposed = false;

    function updateDisplays() {
        for (const display of displays) {
            const {run, image, timeLabel} = display;

            // Find the frame corresponding to the shared time.
            let index = 0;

            while (
                index < run.times.length - 1 &&
                run.times[index + 1] <= simulatedTime
            ) {
                index++;
            }

            if (index !== display.lastIndex) {
                image.src = run.frames[index];
                display.lastIndex = index;
            }

            timeLabel.textContent =
                `Simulated time: ${simulatedTime.toFixed(2)} s`;
        }

        sharedLabel.textContent =
            `Shared simulated time: ${simulatedTime.toFixed(2)} / ` +
            `${endTime.toFixed(2)} s`;

        slider.value = String(simulatedTime);
    }

    function animate(timestamp) {
        if (disposed || !playing) return;

        if (lastTimestamp !== null && endTime > 0) {
            simulatedTime +=
                ((timestamp - lastTimestamp) / durationMs) * endTime;

            if (simulatedTime >= endTime) {
                simulatedTime = simulatedTime % endTime;
            }
        }

        lastTimestamp = timestamp;
        updateDisplays();

        animationId = requestAnimationFrame(animate);
    }

    playButton.onclick = () => {
        playing = !playing;

        playButton.textContent = playing ? "Pause" : "Play";
        slider.disabled = playing;
        lastTimestamp = null;

        if (playing) {
            animationId = requestAnimationFrame(animate);
        } else if (animationId !== null) {
            cancelAnimationFrame(animationId);
            animationId = null;
        }
    };

    slider.oninput = () => {
        if (playing) return;

        simulatedTime = Number(slider.value);
        updateDisplays();
    };

    updateDisplays();
    animationId = requestAnimationFrame(animate);

    return () => {
        disposed = true;
        if (animationId !== null) {
            cancelAnimationFrame(animationId);
        }
        playButton.onclick = null;
        slider.oninput = null;
    };
}
"""
)

# ------------------------------------------------------------
# Initial state reconstruction error map
#
# d(r) = || r - forward(inverse(r)) ||
#
# This is computed once and cached. Changing the display
# threshold does not require recalculating the map.
# ------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=20)
def calculate_initial_state_map(xmin, xmax, ymin, ymax):
    sim = load_simulator()

    delta_N_values = np.linspace(xmin, xmax, 101)
    delta_S_values = np.linspace(ymin, ymax, 126)

    NN, SS = np.meshgrid(delta_N_values, delta_S_values)

    target_states = np.column_stack([
        NN.ravel(),
        SS.ravel(),
    ])

    latent_states = sim.inverse_regression.predict(
        target_states
    )
    realized_states = sim.forward_regression.predict(
        latent_states
    )

    distances = np.linalg.norm(
        target_states - realized_states,
        axis=1,
    )

    distance_map = distances.reshape(NN.shape)

    return delta_N_values, delta_S_values, distance_map




try:
    simulator = load_simulator()
except Exception as exc:
    st.error("Could not load the trained digital twin.")
    st.exception(exc)
    st.stop()


# ------------------------------------------------------------
# Initialize session history
# ------------------------------------------------------------

if "experiments" not in st.session_state:
    st.session_state.experiments = []

if "next_experiment_id" not in st.session_state:
    st.session_state.next_experiment_id = 1


if "initial_delta_N" not in st.session_state:
    st.session_state.initial_delta_N = -0.10

if "initial_delta_S" not in st.session_state:
    st.session_state.initial_delta_S = 0.50


INITIAL_PHASE_VIEW = {
    "x": [-0.5, 0.5],
    "y": [-1.0, 1.5],
}

if "phase_view" not in st.session_state:
    st.session_state.phase_view = {
        "x": INITIAL_PHASE_VIEW["x"].copy(),
        "y": INITIAL_PHASE_VIEW["y"].copy(),
    }



def on_phase_view_changed():
    event = st.session_state.get(
        "fermionic_phase_plot_widget", {}
    )
    request = event.get("view_changed")

    if not isinstance(request, dict):
        return

    action = request.get("action")

    if action == "reset":
        st.session_state.phase_view = {
            "x": INITIAL_PHASE_VIEW["x"].copy(),
            "y": INITIAL_PHASE_VIEW["y"].copy(),
        }
        return

    if action not in ("in", "out"):
        return

    factor = 0.75 if action == "in" else 1.0 / 0.75

    old_view = st.session_state.phase_view
    new_view = {}

    for axis in ("x", "y"):
        low, high = old_view[axis]
        center = (low + high) / 2.0
        half_width = (high - low) * factor / 2.0

        new_view[axis] = [
            center - half_width,
            center + half_width,
        ]

    st.session_state.phase_view = new_view




def on_phase_portrait_click():
    event = st.session_state.get(
        "fermionic_phase_plot_widget", {}
    )

    clicked = event.get("clicked")

    if not clicked:
        return

    st.session_state.initial_delta_N = float(
        clicked["x"]
    )
    st.session_state.initial_delta_S = float(
        clicked["y"]
    )

    if st.session_state.get("auto_run_on_click", False):
        st.session_state.pending_phase_run = True

def on_cloud_selection_change():
    event = st.session_state.get("cloud_comparison_widget", {})
    selection = event.get("selection")

    if not isinstance(selection, dict):
        return

    slot = selection.get("slot")
    run_id = selection.get("run_id")

    if slot not in ("a", "b"):
        return

    run_id = None if run_id is None else int(run_id)

    previous_ids = {
        experiment["id"]
        for experiment in st.session_state.experiments[:-1]
    }

    if run_id is not None and run_id not in previous_ids:
        return

    st.session_state[f"cloud_{slot}_id"] = run_id
    st.session_state[f"cloud_{slot}_manual"] = True

    other_slot = "b" if slot == "a" else "a"

    # Prevent displaying the same experiment twice.
    if (
        run_id is not None
        and st.session_state.get(f"cloud_{other_slot}_id") == run_id
    ):
        st.session_state[f"cloud_{other_slot}_id"] = None
        st.session_state[f"cloud_{other_slot}_manual"] = True

# ------------------------------------------------------------
# Sidebar: experimental parameters
# ------------------------------------------------------------
st.html("""
<style>
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        transform: translateY(-60px) !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.6rem !important;
    }
</style>
""")

# Allow MacBook trackpad scrolling over sidebar number inputs.
sidebar_scroll_fix = st.components.v2.component(
    name="sidebar_number_scroll_fix",
    js=r"""
export default function() {
  const onWheel = (event) => {
    const input = event.target.closest?.(
      '[data-testid="stSidebar"] [data-testid="stNumberInput"] input'
    );

    if (!input) return;

    const sidebar = input.closest('[data-testid="stSidebar"]');

    let scroller = input.parentElement;

    while (scroller && sidebar && sidebar.contains(scroller)) {
      const style = window.getComputedStyle(scroller);

      if (
        scroller.scrollHeight > scroller.clientHeight &&
        /auto|scroll/.test(style.overflowY)
      ) {
        break;
      }

      scroller = scroller.parentElement;
    }

    if (!scroller || !sidebar.contains(scroller)) return;

    event.preventDefault();

    const multiplier =
      event.deltaMode === 1 ? 16 :
      event.deltaMode === 2 ? scroller.clientHeight : 1;

    scroller.scrollTop += event.deltaY * multiplier;
  };

  document.addEventListener("wheel", onWheel, {
    capture: true,
    passive: false
  });

  return () => {
    document.removeEventListener("wheel", onWheel, true);
  };
}
"""
)

sidebar_scroll_fix(key="sidebar_number_scroll_fix")

with st.sidebar:

    st.header("Experiment setup")

    #st.caption(
    #    "The neural ODE and regression hyperparameters "
    #    "are fixed. These controls change only the "
    #    "synthetic experiment."
    #)

    # Use number inputs rather than restrictive sliders:
    # this also permits initial state extrapolation.

    # Initial-state selection instructions.
    #st.caption(
    #    "Set the target initial state by entering the "
    #    "imbalances below, or simply **click anywhere "
    #    "inside the phase portrait** to select a point. "
    #    "We recommend choosing a point in the green region."
    #)

    #st.caption(
    #    "Click the observable phase-space plot to select the target "
    #    "initial state, or enter it below. We recommend choosing "
    #    "a point in the green region."
    #)
    st.caption(
        "Click the observable phase-space plot to select the target "
        "initial state, or enter it below. We recommend choosing "
        "a point in the green region. Hover over the question-mark "
        "icon beside 'Show initial state consistency regions' "
        "to learn why."
    )

    delta_N_initial = st.number_input(
        r"Initial particle imbalance, $\Delta N_0 / N$",
        key="initial_delta_N",
        step=0.01,
        format="%.3f",
    )

    delta_S_initial = st.number_input(
        r"Initial entropy imbalance, $\Delta S_0 / (N k_B)$",
        key="initial_delta_S",
        step=0.05,
        format="%.3f",
    )

    st.html("""
        <hr style="
            margin: 8px 0;
            border: none;
            border-top: 1px solid #d1d5db;
        ">
    """)

    width_um = st.number_input(
        r"Channel width $\mathrm{w}$ ($\mu$m)",
        value=6.0,
        step=0.5,
        format="%.3f",
    )

    t_final = st.number_input(
        r"Evolution time $t_{\mathrm{final}}$ (s)",
        value=1.0,
        step=0.1,
        format="%.2f",
    )

    # ------------------------------------------------------------
    # Validate physical experiment parameters
    # ------------------------------------------------------------

    valid_parameters = (width_um > 0) and (t_final > 0)

    if width_um <= 0:
        st.error("Channel width must be greater than 0 µm.")

    if t_final <= 0:
        st.error("Evolution time must be greater than 0 s.")
    
    st.html("""
        <hr style="
            margin: 8px 0;
            border: none;
            border-top: 1px solid #d1d5db;
        ">
    """)

    auto_run_on_click = st.toggle(
        "Auto-run on plot click",
        value=False,
        key="auto_run_on_click",
        help=(
            "When enabled, clicking the observable phase-space plot "
            "selects the target initial state and immediately "
            "runs an experiment."
        ),
    )

    run_button = st.button(
        "Run Experiment",
        type="primary",
        width="stretch",
        disabled=not valid_parameters,
        help=(
            "Run an experiment using the current initial state, "
            "channel width, and evolution time. "
            "Channel width and evolution time must both be positive."
        ),
    )

    clear_button = st.button(
        "Clear Plot",
        width="stretch",
    )

    st.html("""
        <hr style="
            margin: 8px 0;
            border: none;
            border-top: 1px solid #d1d5db;
        ">
    """)

    with st.expander(
        "Initial state consistency",
        expanded=True,
    ):
        consistency_threshold = st.number_input(
            "Reconstruction error threshold",
            min_value=0.0,
            value=0.10,
            step=0.05,
            format="%.3f",
        )

        st.caption(
            r"The reconstruction error $d$ measures how closely the model "
            "reproduces the requested initial state. "
            "States with errors at or below the selected threshold are shown "
            "in green; others are shown in pink. "
            r"The default threshold $d_{\mathrm{threshold}} = 0.100$ is used in the paper. "
            "For more details, hover over the question-mark icon beside "
            "'Show initial state consistency regions'."
        )

# ------------------------------------------------------------
# Clear the current experiment history
# ------------------------------------------------------------

if clear_button:
    st.session_state.experiments = []
    st.session_state.next_experiment_id = 1

    st.session_state.cloud_a_id = None
    st.session_state.cloud_b_id = None

    st.session_state.cloud_a_manual = False
    st.session_state.cloud_b_manual = False

    st.session_state.cloud_latest_seen = None


# ------------------------------------------------------------
# Run an experiment
# ------------------------------------------------------------

animated_experiment_id = None

auto_run_requested = st.session_state.pop(
    "pending_phase_run", False
)

if valid_parameters and (run_button or auto_run_requested):

    try:
        with st.spinner("Integrating the neural ODE..."):

            result = simulator.run_experiment(
                delta_N_initial=delta_N_initial,
                delta_S_initial=delta_S_initial,
                width_um=width_um,
                t_final=t_final,
                consistency_threshold=consistency_threshold,
            )

        experiment_id = (
            st.session_state.next_experiment_id
        )

        st.session_state.next_experiment_id += 1

        experiment = {
            "id": experiment_id,
            "label": (
                f"Run {experiment_id}: "
                f"w = {width_um:.2f} µm, "
                f"t = {t_final:.2f} s"
            ),
            "result": result,
            "threshold": consistency_threshold,
        }

        st.session_state.experiments.append(
            experiment
        )

        animated_experiment_id = experiment_id


    except Exception as exc:
        if "step budget" in str(exc).lower():
            st.error(
                "The simulation could not be completed because the ODE solver "
                "reached its computational limit (approximately 20 s of evolution). "
                "Try reducing the evolution time below 20 s and running "
                "the experiment again."
            )
        else:
            st.error(
                "The simulation could not be completed for the selected "
                "parameters. Try a shorter evolution time or different "
                "initial conditions."
            )


# ------------------------------------------------------------
# Show the empirical support region
# ------------------------------------------------------------

width_min, width_max = simulator.width_range_um
time_min, time_max = simulator.time_range_s


# ------------------------------------------------------------
# Experimental coverage and model limitations
# ------------------------------------------------------------

with st.expander(
    "Experimental coverage and model limitations",
    expanded=False,
):
    st.write(
        f"Observed channel widths: "
        f"**{width_min:.2f}–{width_max:.2f} µm**"
    )

    st.write(
        f"Observed evolution times: "
        f"**{time_min:.2f}–{time_max:.2f} s**"
    )

    st.markdown(
        "**Interpreting the predictions**"
    )

    st.write(
        "The digital twin reproduces many features of the "
        "experimental dynamics, but its predictions are not "
        "guaranteed to be physically accurate in every regime, "
        "even within the experimentally observed parameter ranges."
    )

    st.write(
        "The green region in the phase portrait indicates that "
        "the requested initial state can be reconstructed within "
        "the selected regression-consistency threshold. "
        "It does not guarantee accurate subsequent dynamics."
    )

    st.write(
        "Some predictions may be less reliable near the boundaries "
        "of the experimental dataset or when extrapolating beyond "
        "the observed channel widths and evolution times. "
        "Unphysical dynamics may also occur within those ranges."
    )

    st.write(
        "Potential improvements include additional experimental "
        "training data, alternative model architectures, improved "
        "data processing, and more explicit physical constraints. "
        "The relative importance of these factors is not yet established. "
        "In particular, the model does not explicitly enforce "
        "relaxation toward thermodynamic equilibrium at long times."
    )

    st.info(
        "An extrapolation warning is displayed when the selected "
        "channel width or evolution time lies outside the "
        "experimentally observed range. However, predictions "
        "within the observed ranges are not guaranteed to be "
        "physically accurate. Extrapolation remains available "
        "for exploratory use."
    )



# ------------------------------------------------------------
# Phase portrait
# ------------------------------------------------------------

st.subheader("Running Experiments in Observable Phase Space")


#st.markdown(
#    "**Recommended:** Choose the target initial state from the "
#    "**green region** of the phase portrait, where the initial "
#    "state reconstruction error satisfies "
#    r"$d \leq 0.10$ (the default threshold). "
#    "Outside this region, the model may not accurately reproduce "
#    "the selected initial state, and the dynamics are less reliable."
#)

#show_consistency_map = st.checkbox(
#    "Show recommended initial state region",
#    value=True,
#    help=(
#        "Shading shows where the inverse and forward "
#        "regression maps reproduce the requested initial "
#        "state within the selected discrepancy threshold."
#    ),
#)

show_consistency_map = st.checkbox(
    "Show initial state consistency regions",
    value=True,
    #help=(
    #    "Green: reconstruction error d is at or below the selected "
    #    "threshold (recommended initial states). "
    #    "Pink: d exceeds the threshold (less reliable initial states). "
    #    "Here d measures the distance between the requested and "
    #    "realized initial imbalances after mapping into PCA space "
    #    "and back. A smaller d indicates better reconstruction "
    #    "agreement, but does not guarantee accurate dynamics."
    #),
    help=(
        r"**Green region (recommended for initial-state selection):** "
        r"$d \leq d_{\mathrm{threshold}}$.  "
        "\n"
        r"**Pink region (outside the recommended region):** "
        r"$d > d_{\mathrm{threshold}}$."
        "\n\n"
        r"The **reconstruction error** $d$ measures the distance between "
        "the requested (target) and realized initial imbalances after "
        "mapping into PCA space and back. "
        r"The default threshold $d_{\mathrm{threshold}} = 0.100$ "
        "is used in the paper. "
        "The green region is preferred because smaller reconstruction "
        "errors indicate better agreement between the requested and "
        "realized initial states, which may improve the reliability "
        "of the predicted dynamics. "
        "However, this does not guarantee accurate dynamics."
    ),
)





#st.caption(
#    r"The initial state reconstruction error $d$ measures how closely "
#    "the requested initial imbalances are reproduced after mapping "
#    "them into the PCA representation and back. "
#    r"Smaller $d$ means better agreement; it does not guarantee "
#    "accurate subsequent dynamics."
#)



# Check reconstruction consistency of the currently
# requested initial state without integrating the ODE.
requested = np.array([[
    delta_N_initial,
    delta_S_initial,
]])

latent_initial = simulator.inverse_regression.predict(
    requested
)

realized = simulator.forward_regression.predict(
    latent_initial
)

selected_d = float(
    np.linalg.norm(requested[0] - realized[0])
)

st.caption(
    "Target (selected) initial state: "
    rf"$\left(\Delta N_0/N,\ \Delta S_0/Nk_B\right)"
    rf" = ({delta_N_initial:.3f},\ {delta_S_initial:.3f})$"
    rf"  $\quad\big|\quad$ Reconstruction error $d = {selected_d:.4f}$"
)


# ============================================================
# Prominent extrapolation warning banner
#
# Displayed above the phase portrait.
#
# The warning refers to the latest successfully completed
# experiment, not to unsimulated sidebar parameters.
#
# A warning is displayed only when the channel width or
# evolution time lies outside the experimentally observed
# range.
#
# No warning does not imply that the predicted dynamics
# are guaranteed to be physically accurate.
# ============================================================


# ------------------------------------------------------------
# Obtain the latest completed experiment
# ------------------------------------------------------------

latest_warning_experiment = (
    st.session_state.experiments[-1]
    if st.session_state.experiments
    else None
)


if latest_warning_experiment is not None:

    latest_result = latest_warning_experiment["result"]
    #latest_run_id = latest_warning_experiment["id"]

    warning_width_um = float(
        latest_result["width_um"]
    )

    warning_time_s = float(
        latest_result["times"][-1]
    )

    # --------------------------------------------------------
    # Check extrapolation beyond observed experimental ranges
    # --------------------------------------------------------

    width_extrapolation = (
        warning_width_um < width_min
        or warning_width_um > width_max
    )

    time_extrapolation = (
        warning_time_s < time_min
        or warning_time_s > time_max
    )

    # --------------------------------------------------------
    # Construct warning text
    # --------------------------------------------------------

    warning_items = []

    if width_extrapolation:

        warning_items.append(
            f"Width: {warning_width_um:.3f} µm "
            f"(observed: {width_min:.2f}–{width_max:.2f} µm)"
        )

    if time_extrapolation:

        warning_items.append(
            f"Time: {warning_time_s:.2f} s "
            f"(observed: {time_min:.2f}–{time_max:.2f} s)"
        )

    # --------------------------------------------------------
    # Display one red banner if either parameter extrapolates
    # --------------------------------------------------------

    if warning_items:

        warning_details = (
            " &nbsp; | &nbsp; ".join(
                escape(item)
                for item in warning_items
            )
        )

        st.html(
            f"""
            <div role="alert" style="
                display:flex;
                align-items:center;
                flex-wrap:wrap;
                gap:10px 18px;
                padding:12px 16px;
                margin:8px 0 12px 0;
                background:#fff1f2;
                border:1px solid #fda4af;
                border-radius:9px;
                color:#991b1b;
                font-family:inherit;
                font-size:14px;
                line-height:1.5;
            ">

                <span style="
                    font-size:19px;
                    line-height:1;
                ">
                    ⚠️
                </span>

                <strong style="
                    font-size:15px;
                    white-space:nowrap;
                ">
                    Latest experiment — Extrapolation warning
                </strong>

                <span style="
                    font-size:13px;
                ">
                    {warning_details}
                </span>

            </div>
            """
        )


# ------------------------------------------------------------
# Permanent, understated reliability reminder
# ------------------------------------------------------------

st.caption(
    "Model predictions are not guaranteed to be physically "
    "accurate, even within the observed parameter ranges "
    "and the green initial-state consistency region. "
    "See 'Experimental coverage and model limitations' above."
)


if selected_d > consistency_threshold:
    st.warning(
        "The target (selected) initial state is outside the "
        "recommended reconstruction-consistency region."
    )


experiments = st.session_state.experiments

#if not experiments:
#    st.info(
#        "Choose parameters in the sidebar and click "
#        "'Run Experiment' to display the first trajectory."
#    )

if not experiments:
    st.info(
        "Choose parameters in the sidebar and click "
        "'Run Experiment' to display the first trajectory. "
        "Alternatively, enable 'Auto-run on plot click' in the sidebar "
        "to run experiments directly by clicking the phase-space plot."
    )

with st.container():
    fig = go.Figure()

    # ------------------------------------------------------------
    # Background: initial state reconstruction consistency
    # ------------------------------------------------------------

    if show_consistency_map:

        
        view = st.session_state.phase_view
        xmin, xmax = view["x"]
        ymin, ymax = view["y"]

        # Extend the calculation slightly beyond the visible
        # axes to avoid gaps along the edges.
        xpad = 0.05 * (xmax - xmin)
        ypad = 0.05 * (ymax - ymin)

        (
            map_delta_N,
            map_delta_S,
            distance_map,
        ) = calculate_initial_state_map(
            round(xmin - xpad, 4),
            round(xmax + xpad, 4),
            round(ymin - ypad, 4),
            round(ymax + ypad, 4),
        )


        # Binary map, based on the user-selected threshold.
        recommended = (
            distance_map <= consistency_threshold
        ).astype(float)

        fig.add_trace(
            go.Heatmap(
                x=map_delta_N,
                y=map_delta_S,
                z=recommended,
                zmin=0,
                zmax=1,
                colorscale=[
                    [0.0, "#f3d9d4"],
                    [0.499, "#f3d9d4"],
                    [0.5, "#bbdccc"],
                    [1.0, "#bbdccc"],
                ],
                opacity=0.38,
                showscale=False,
                hoverinfo="skip",
                name="Initial state consistency",
            )
        )

        # Boundary corresponding to d = threshold.
        fig.add_trace(
            go.Contour(
                x=map_delta_N,
                y=map_delta_S,
                z=distance_map,
                contours=dict(
                    start=consistency_threshold,
                    end=consistency_threshold + 0.0001,
                    size=0.0001,
                    coloring="lines",
                    showlabels=False,
                ),
                line=dict(
                    color="#26836e",
                    width=2,
                ),
                showscale=False,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # ------------------------------------------------------------
    # Existing experiment trajectories
    # ------------------------------------------------------------

    trajectory_colors = [
        "#0072B2",  # Blue
        "#D55E00",  # Vermilion
        "#009E73",  # Green
        "#CC79A7",  # Purple-pink
        "#56B4E9",  # Sky blue
        "#C44E52",  # Red
        "#8172B2",  # Violet
        "#937860",  # Brown
        "#64B5CD",  # Teal
        "#B8860B",  # Golden brown
        "#7B2D8D",  # Deep purple
        "#4D9221",  # Olive green
    ]

    trajectory_dashes = [
        "solid",
        "dash",
        "dot",
        "dashdot",
        "longdash",
        "longdashdot",
    ]

    for experiment in experiments:


        result = experiment["result"]

        times = np.asarray(result["times"])
        dN = np.asarray(result["delta_N"])
        dS = np.asarray(result["delta_S"])

        label = experiment["label"]

        trajectory_color = trajectory_colors[
            (experiment["id"] - 1) % len(trajectory_colors)
        ]

        # Same starting state and channel width means
        # trajectories overlap over their shared time interval.
        run_index = experiment["id"] - 1

        dash_index = (
            run_index % len(trajectory_dashes)
            + run_index // len(trajectory_colors)
        ) % len(trajectory_dashes)

        trajectory_dash = trajectory_dashes[dash_index]

        # One curve per completed experiment.
        fig.add_trace(
            go.Scatter(
                x=dN,
                y=dS,
                mode="lines",
                name=(
                    f"Run {experiment['id']} · "
                    f"{result['width_um']:.1f} µm · "
                    f"{float(times[-1]):.1f} s"
                ),
                customdata=times,
                hovertemplate=(
                    "(ΔN/N, ΔS/(Nk_B)) = (%{x:.4f}, %{y:.4f})"
                    "<br>Time: %{customdata:.3f} s"
                    f"<extra>{label}</extra>"
                ),
                line=dict(
                    width=3,
                    color=trajectory_color,
                    dash=trajectory_dash,
                ),
            )
        )

        # Realized initial condition.
        fig.add_trace(
            go.Scatter(
                x=[dN[0]],
                y=[dS[0]],
                mode="markers",
                showlegend=False,
                name=f"{label} — initial",
                marker=dict(
                    color=trajectory_color,
                    size=9,
                    symbol="circle",
                ),
                hovertemplate=(
                    "Realized initial state"
                    "<br>(ΔN₀/N, ΔS₀/(Nk_B)) = (%{x:.4f}, %{y:.4f})"
                    "<extra></extra>"
                ),
            )
        )

        # Final simulated point.
        fig.add_trace(
            go.Scatter(
                x=[dN[-1]],
                y=[dS[-1]],
                mode="markers",
                showlegend=False,
                name=f"{label} — final",
                marker=dict(
                    size=12,
                    symbol="star",
                    color=trajectory_color,
                ),
                hovertemplate=(
                    "Last simulated point"
                    "<br>(ΔN/N, ΔS/(Nk_B)) = (%{x:.4f}, %{y:.4f})"
                    "<extra></extra>"
                ),
            )
        )

    
    


    # Thermodynamic equilibrium at the origin.
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            name="Thermodynamic equilibrium",
            showlegend=False,
            marker=dict(
                color="purple",
                size=12,
                symbol="x",
            ),
            hovertemplate=(
                "Thermodynamic equilibrium"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        xaxis_title=r"$\Delta N/N$",
        yaxis_title=r"$\Delta S/(N k_B)$",
        height=620,
        hovermode="closest",
        showlegend=False,
        margin=dict(
            l=85,
            r=25,
            t=25,
            b=65,
        ),
    )

    fig.update_xaxes(
        title_standoff=10,
        automargin=True,
        range=st.session_state.phase_view["x"],
    )

    fig.update_yaxes(
        title_standoff=12,
        automargin=True,
        range=st.session_state.phase_view["y"],
    )

    fig.update_xaxes(
        zeroline=True,
        zerolinecolor="gray",
    )

    fig.update_yaxes(
        zeroline=True,
        zerolinecolor="gray",
    )


    


    # Show the requested initial state, even before running.
    fig.add_trace(
        go.Scatter(
            x=[delta_N_initial],
            y=[delta_S_initial],
            mode="markers",
            marker=dict(
                color="#e69f00",
                size=13,
                symbol="cross",
                line=dict(color="black", width=1),
            ),
            name="Target (selected) initial state",
            showlegend=False,
            hovertemplate=(
                "Requested initial state"
                "<br>(ΔN₀/N, ΔS₀/(Nk_B)) = (%{x:.3f}, %{y:.3f})"
                "<extra></extra>"
            ),
        )
    )


    #st.code(
    #    f"Stored view: {st.session_state.phase_view}",
    #    language="text",
    #)

    plot_col, legend_col = st.columns([4, 1.3])
    

    
    with plot_col:
        phase_plot(
            fig,
            on_click=on_phase_portrait_click,
            on_view_change=on_phase_view_changed,
            animate_run_id=animated_experiment_id,
        )

        # --------------------------------------------------------
        # Separate experiment legend
        # --------------------------------------------------------

        if experiments:
            legend_items = []

            for experiment in experiments:
                run_id = experiment["id"]
                result = experiment["result"]

                color = trajectory_colors[
                    (run_id - 1) % len(trajectory_colors)
                ]

                run_index = run_id - 1

                dash_index = (
                    run_index % len(trajectory_dashes)
                    + run_index // len(trajectory_colors)
                ) % len(trajectory_dashes)

                dash_style = trajectory_dashes[dash_index]

                svg_dash_patterns = {
                    "solid": None,
                    "dash": "9,5",
                    "dot": "2,3",
                    "dashdot": "9,4,2,4",
                    "longdash": "15,5",
                    "longdashdot": "15,4,2,4",
                }

                dash_pattern = svg_dash_patterns[dash_style]

                dash_attribute = (
                    f'stroke-dasharray="{dash_pattern}"'
                    if dash_pattern is not None
                    else ""
                )

                label = escape(
                    f"Run {run_id} · "
                    f"{result['width_um']:.1f} µm · "
                    f"{float(result['times'][-1]):.1f} s"
                )

                css_dash_patterns = {
                    "solid": "none",
                    "dash": "10px 5px",
                    "dot": "2px 4px",
                    "dashdot": "10px 4px 2px 4px",
                    "longdash": "16px 5px",
                    "longdashdot": "16px 4px 2px 4px",
                }

                pattern = css_dash_patterns[dash_style]

                if dash_style == "solid":
                    line_style = f"background:{color};"
                else:
                    lengths = [int(v.replace("px", "")) for v in pattern.split()]
                    stops = []
                    position = 0
                    for i, length in enumerate(lengths):
                        next_position = position + length
                        segment_color = color if i % 2 == 0 else "transparent"
                        stops.append(
                            f"{segment_color} {position}px {next_position}px"
                        )
                        position = next_position

                    line_style = (
                        "background:repeating-linear-gradient("
                        "to right,"
                        + ",".join(stops)
                        + ");"
                    )

                legend_items.append(
                    f'<div style="display:flex; align-items:center; '
                    f'gap:6px; white-space:nowrap;">'
                    f'<span style="display:inline-block; '
                    f'width:28px; height:3px; flex-shrink:0; '
                    f'{line_style}"></span>'
                    f'<span>{label}</span>'
                    f'</div>'
                )

            st.html(
                '<div style="'
                'margin-left:120px;'
                'margin-right:0px;'
                '">'
                '<div style="'
                'display:grid;'
                'grid-template-columns:repeat(3,minmax(0,1fr));'
                'gap:8px 12px;'
                'max-height:90px;'
                'overflow-y:auto;'
                'font-size:11px;'
                'padding:8px 4px;'
                '">'
                + "".join(legend_items)
                + '</div></div>'
            )

        legend_spacer, legend_left, legend_right = st.columns(
            [0.3, 1.1, 1]
        )

        with legend_left:
            if show_consistency_map:
                st.html(
                    f"""
                    <div style="font-size:12px; line-height:1.8;">
                        <b>Initial state consistency</b>
                        <div>
                            <span style="color:#69a78a;">■</span>
                            Recommended:
                            <i>d</i> ≤ {consistency_threshold:.2f}
                        </div>
                        <div>
                            <span style="color:#dca8a0;">■</span>
                            Outside:
                            <i>d</i> &gt; {consistency_threshold:.2f}
                        </div>
                    </div>
                    """
                )
            else:
                st.caption("Consistency shading is hidden.")

        with legend_right:
            st.html(
                """
                <div style="font-size:12px; line-height:1.8;">
                    <b>Plot symbols</b>
                    <div>
                        <span style="color:#e69f00;">✚</span>
                        Initial state (target)
                        &nbsp;&nbsp;
                        ● Initial state (realized)
                    </div>
                    <div>
                        ★ Final state
                        &nbsp;&nbsp;
                        <span style="color:purple;">✖</span>
                        Thermodynamic equilibrium
                    </div>
                </div>
                """
            )

    with legend_col:

        if experiments:

            st.markdown("**Predicted Quantum Gas Images**")

            st.markdown(
                "<div style='font-size:12px; font-style:italic; "
                "color:#777; margin-top:-18px; margin-bottom:12px;'>"
                "Reconstructed from PCA space."
                "</div>",
                unsafe_allow_html=True,
            )

            # Latest experiment is always the first slot.
            latest_experiment = experiments[-1]

            # Previous experiments, newest first.
            previous_experiments = list(reversed(experiments[:-1]))

            previous_ids = [
                experiment["id"]
                for experiment in previous_experiments
            ]

            experiments_by_id = {
                experiment["id"]: experiment
                for experiment in experiments
            }

            # Automatic defaults for comparison slots.
            auto_a = previous_ids[0] if len(previous_ids) >= 1 else None
            auto_b = previous_ids[1] if len(previous_ids) >= 2 else None

            st.session_state.setdefault("cloud_a_id", auto_a)
            st.session_state.setdefault("cloud_b_id", auto_b)

            st.session_state.setdefault("cloud_a_manual", False)
            st.session_state.setdefault("cloud_b_manual", False)

            st.session_state.setdefault("cloud_latest_seen", None)

            # Update automatic selections when a new run is added.
            if (
                st.session_state.cloud_latest_seen
                != latest_experiment["id"]
            ):
                if not st.session_state.cloud_a_manual:
                    st.session_state.cloud_a_id = auto_a

                if not st.session_state.cloud_b_manual:
                    st.session_state.cloud_b_id = auto_b

                st.session_state.cloud_latest_seen = (
                    latest_experiment["id"]
                )

            # Reset selections that are no longer available.
            if st.session_state.cloud_a_id not in [None] + previous_ids:
                st.session_state.cloud_a_id = auto_a
                st.session_state.cloud_a_manual = False

            selected_a = st.session_state.cloud_a_id

            # Ensure Comparison B doesn't duplicate Comparison A.
            if st.session_state.cloud_b_id not in [None] + previous_ids:
                st.session_state.cloud_b_id = auto_b
                st.session_state.cloud_b_manual = False

            if (
                selected_a is not None
                and st.session_state.cloud_b_id == selected_a
            ):
                st.session_state.cloud_b_id = next(
                    (
                        run_id
                        for run_id in previous_ids
                        if run_id != selected_a
                    ),
                    None,
                )
                st.session_state.cloud_b_manual = False

            selected_b = st.session_state.cloud_b_id

            selected_ids = [
                latest_experiment["id"],
                selected_a,
                selected_b,
            ]

            selected_experiments = [
                (
                    slot_index,
                    experiments_by_id[run_id],
                )
                for slot_index, run_id in enumerate(
                    selected_ids, start=1
                )
                if run_id is not None
            ]

            # Labels and values for the in-image dropdowns.
            cloud_options = []

            for experiment in previous_experiments:
                result = experiment["result"]
                target = np.asarray(result["target_initial_state"])

                cloud_options.append({
                    "id": experiment["id"],
                    "label": (
                        f"Run {experiment['id']}: "
                        f"w={result['width_um']:.1f} µm · "
                        f"t={float(result['times'][-1]):.2f} s · "
                        f"(ΔN₀/N, ΔS₀/NkB)="
                        f"({target[0]:+.2f}, {target[1]:+.2f})"
                    ),
                })

            reconstructed_runs = []

            for slot_index, experiment in selected_experiments:
                try:
                    reconstructed = make_cloud_frames(
                        simulator,
                        experiment["result"],
                    )

                    reconstructed_runs.append(
                        (slot_index, experiment, reconstructed)
                    )

                except Exception as exc:
                    st.warning(
                        f"Could not reconstruct Run {experiment['id']}."
                    )
                    st.caption(str(exc))

            if reconstructed_runs:

                # One shared intensity scale across the three runs.
                intensity_min = min(
                    float(np.min(run_data["images"]))
                    for _, _, run_data in reconstructed_runs
                )

                intensity_max = max(
                    float(np.max(run_data["images"]))
                    for _, _, run_data in reconstructed_runs
                )

                intensity_range = intensity_max - intensity_min

                viewer_runs = []

                for slot_index, experiment, run_data in reconstructed_runs:

                    if slot_index == 1:
                        heading = (
                            f"Latest experiment — Run {experiment['id']}"
                        )
                    else:
                        heading = (
                            "Comparison A"
                            if slot_index == 2
                            else "Comparison B"
                        )

                    result = experiment["result"]

                    target = np.asarray(
                        result["target_initial_state"],
                        dtype=float,
                    )

                    details = (
                        f"w = {result['width_um']:.2f} µm"
                        f" · t_final = {result['times'][-1]:.2f} s"
                    )

                    #initial_details = (
                    #    f"Target: ΔN₀/N = {target[0]:+.3f}"
                    #    f" · ΔS₀/(Nk<sub>B</sub>) = {target[1]:+.3f}"
                    #)
                    initial_details = (
                        "Target init. state:  "
                        "(ΔN<sub>0</sub>/N, ΔS<sub>0</sub>/Nk<sub>B</sub>)"
                        f" = ({target[0]:+.3f}, {target[1]:+.3f})"
                    )

                    encoded_frames = []

                    for cloud_image in run_data["images"]:

                        if intensity_range > 0:
                            normalized = (
                                (cloud_image - intensity_min)
                                / intensity_range
                            )
                        else:
                            normalized = np.zeros_like(cloud_image)

                        normalized = np.clip(normalized, 0, 1)

                        rgb = (
                            colormaps["viridis"](normalized)[..., :3]
                            * 255
                        ).astype(np.uint8)

                        frame = Image.fromarray(rgb, mode="RGB")

                        buffer = io.BytesIO()
                        frame.save(buffer, format="PNG")

                        encoded = base64.b64encode(
                            buffer.getvalue()
                        ).decode("ascii")

                        encoded_frames.append(
                            f"data:image/png;base64,{encoded}"
                        )

                    viewer_runs.append({
                        "slot": slot_index,
                        "heading": heading,
                        "details": details,
                        "initial_details": initial_details,
                        "times": run_data["times"],
                        "frames": encoded_frames,
                    })

                populated_slots = {
                    run["slot"] for run in viewer_runs
                }

                for slot_index, heading in (
                    (2, "Comparison A"),
                    (3, "Comparison B"),
                ):
                    if slot_index not in populated_slots:
                        viewer_runs.append({
                            "slot": slot_index,
                            "heading": heading,
                            "details": "",
                            "initial_details": "",
                            "times": [],
                            "frames": [],
                        })

                viewer_runs.sort(key=lambda run: run["slot"])

                cloud_comparison_widget(
                    key="cloud_comparison_widget",
                    data={
                        "runs": viewer_runs,
                        "options": cloud_options,
                        "selected_a": selected_a,
                        "selected_b": selected_b,
                    },
                    on_selection_change=on_cloud_selection_change,
                )

                #st.caption(
                #    "Reconstructed from the neural ODE's "
                #    "predicted PCA states."
                #)

            st.html("""
                <hr style="
                    margin: 0.1rem 0 0.3rem 0;
                    border: none;
                    border-top: 1px solid #dddddd;
                ">
            """)

        


    # --------------------------------------------------------
    # Inspect a specific experiment
    # --------------------------------------------------------

    if not experiments:
        st.stop()

    st.subheader("Experiment Inspector")

    options = list(range(len(experiments)))

    selected_index = st.selectbox(
        "Select an experiment",
        options=options,
        format_func=lambda i: (
            f"Run {experiments[i]['id']}: "
            f"w={experiments[i]['result']['width_um']:.1f} µm · "
            f"t={float(experiments[i]['result']['times'][-1]):.2f} s · "
            f"(ΔN₀/N, ΔS₀/NkB)="
            f"({experiments[i]['result']['target_initial_state'][0]:+.2f}, "
            f"{experiments[i]['result']['target_initial_state'][1]:+.2f})"
        ),
        index=len(options) - 1,
    )

    selected = experiments[selected_index]
    result = selected["result"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Channel width",
            f"{result['width_um']:.2f} µm",
        )

    with col2:
        st.metric(
            r"Reconstruction error $d$",
            f"{result['initial_state_distance']:.4f}",
        )

    with col3:
        st.metric(
            "Last simulated time",
            f"{result['times'][-1]:.3f} s",
        )

    # --------------------------------------------------------
    # Scientific validity messages
    # --------------------------------------------------------

    if not result["initial_state_admissible"]:

        st.warning(
            "Initial state consistency warning: "
            "the requested initial imbalances do not "
            "reproduce themselves within the selected "
            "regression threshold. Interpret this "
            "synthetic experiment cautiously."
        )

    if result["width_extrapolation"]:

        st.warning(
            "Width extrapolation: the selected width is "
            "outside the experimentally observed range "
            f"({width_min:.2f}–{width_max:.2f} µm)."
        )

    if result["time_extrapolation"]:

        st.warning(
            "Time extrapolation: the requested evolution "
            "extends beyond the latest experimental "
            f"observation in the dataset used to train this simulator ({time_max:.2f} s)."
        )

    if (
        result["initial_state_admissible"]
        and not result["width_extrapolation"]
        and not result["time_extrapolation"]
    ):
        st.caption(
            "The initial-state reconstruction criterion is satisfied, "
            "and channel width and evolution time are within their "
            "experimentally observed ranges. "
            "This does not guarantee predictive accuracy."
        )

    target_state = np.asarray(result["target_initial_state"])
    realized_state = np.asarray(result["realized_initial_state"])

    st.markdown(
        "**Target initial state:** "
        rf"$\left(\Delta N_0/N,\ \Delta S_0/Nk_B\right)"
        rf" = ({target_state[0]:.5f},\ {target_state[1]:.5f})$"
    )

    st.markdown(
        "**Realized initial state:** "
        rf"$\left(\Delta N_0/N,\ \Delta S_0/Nk_B\right)"
        rf" = ({realized_state[0]:.5f},\ {realized_state[1]:.5f})$"
    )

    # --------------------------------------------------------
    # Time-resolved observables
    # --------------------------------------------------------

    st.html('<div style="height:8px;"></div>')
    st.subheader("Time evolution")
    st.caption(
        f"Predicted dynamics for the selected experiment "
        f"(Run {selected['id']})."
    )

    time_df = pd.DataFrame({
        "Time (s)": result["times"],
        r"$\Delta N / N$": result["delta_N"],
        r"$\Delta S / (N k_B)$": result["delta_S"],
    })

    time_fig = go.Figure()

    time_fig.add_trace(
        go.Scatter(
            x=time_df["Time (s)"],
            y=time_df[r"$\Delta N / N$"],
            mode="lines",
            name=r"$\Delta N / N$",
        )
    )

    time_fig.add_trace(
        go.Scatter(
            x=time_df["Time (s)"],
            y=time_df[r"$\Delta S / (N k_B)$"],
            mode="lines",
            name=r"$\Delta S / (N k_B)$",
        )
    )

    time_fig.update_layout(
        xaxis_title="Time (s)",
        yaxis_title="Imbalance",
        height=350,
        margin=dict(t=35, b=55, l=65, r=30),
    )

    st.plotly_chart(
        time_fig,
        width="stretch",
    )

    # --------------------------------------------------------
    # Download current experiment
    # --------------------------------------------------------

    st.download_button(
        label="Download trajectory as CSV",
        data=time_df.to_csv(index=False),
        file_name=(
            f"digital_twin_run_{selected['id']}.csv"
        ),
        mime="text/csv",
    )

    st.download_button(
        label="Download predicted density animation (GIF)",
        data=make_cloud_gif(
            simulator,
            result,
            playback_ms=3000,
        ),
        file_name=f"digital_twin_run_{selected['id']}.gif",
        mime="image/gif",
    )

    st.caption(
        f"{len(experiments)} experiment(s) currently "
        "stored in this browser session."
    )


st.divider()

st.caption(
    "Research prototype — predictions from a trained "
    "neural ODE of strongly interacting fermionic gas "
    "transport. Extrapolated results are exploratory."
)
