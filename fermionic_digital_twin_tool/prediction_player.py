import base64
import io
import json
from pathlib import Path

import streamlit as st
from PIL import Image


@st.cache_data(show_spinner=False)
def load_prediction_frames(gif_path, modified_time):
    """Extract the saved GIF into individually controllable frames."""

    frames = []

    with Image.open(gif_path) as gif:
        for index in range(gif.n_frames):
            gif.seek(index)

            frame = gif.convert("RGB")

            buffer = io.BytesIO()
            frame.save(buffer, format="PNG")

            encoded = base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")

            frames.append(
                "data:image/png;base64," + encoded
            )

    return frames


def show_prediction_player(
    gif_path,
    final_time_s=1.0,
    playback_ms=3000,
):
    """Show model-generated density images with playback controls."""

    gif_path = Path(gif_path)

    if not gif_path.exists():
        st.info("Prediction animation is not available.")
        return

    frames = load_prediction_frames(
        str(gif_path),
        gif_path.stat().st_mtime_ns,
    )

    if not frames:
        st.warning("No animation frames were found.")
        return

    html = """
    <style>
        body {
            margin: 0;
            font-family: sans-serif;
            color: #31333f;
        }

        .player {
            width: 100%;
            max-width: 600px;
            box-sizing: border-box;
        }

        .image {
            display: block;
            width: 100%;
            height: auto;
            border-radius: 8px;
            image-rendering: pixelated;
        }

        .controls {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-top: 12px;
        }

        button {
            border: 1px solid #d1d5db;
            border-radius: 7px;
            padding: 7px 14px;
            background: white;
            color: #31333f;
            cursor: pointer;
            font-size: 13px;
            min-width: 76px;
        }

        button:hover {
            background: #f3f4f6;
        }

        .time-controls {
            flex: 1;
            min-width: 0;
        }

        input[type="range"] {
            width: 100%;
            margin: 0;
            accent-color: #ff4b4b;
            cursor: pointer;
        }

        .time-label {
            font-size: 12px;
            color: #6b7280;
            margin-top: 5px;
            text-align: right;
        }
    </style>

    <div class="player">
        <img
            id="density-image"
            class="image"
            alt="Predicted quantum gas density"
        >

        <div class="controls">
            <button id="play-button" type="button">
                Pause
            </button>

            <div class="time-controls">
                <input
                    id="time-slider"
                    type="range"
                    min="0"
                    step="1"
                    aria-label="Simulated evolution time"
                >

                <div id="time-label" class="time-label"></div>
            </div>
        </div>
    </div>

    <script>
        const frames = __FRAMES__;
        const finalTime = __FINAL_TIME__;
        const frameDuration = __FRAME_DURATION__;

        const image = document.getElementById("density-image");
        const slider = document.getElementById("time-slider");
        const button = document.getElementById("play-button");
        const label = document.getElementById("time-label");

        let currentFrame = 0;
        let playing = true;

        const lastFrame = frames.length - 1;

        slider.max = String(lastFrame);
        slider.value = "0";

        function updateDisplay() {
            image.src = frames[currentFrame];
            slider.value = String(currentFrame);

            const simulatedTime = lastFrame > 0
                ? finalTime * currentFrame / lastFrame
                : 0;

            label.textContent =
                "Simulated time: " +
                simulatedTime.toFixed(2) +
                " / " +
                finalTime.toFixed(2) +
                " s";
        }

        function setPlaying(value) {
            playing = value;
            button.textContent = playing ? "Pause" : "Play";
        }

        button.addEventListener("click", () => {
            setPlaying(!playing);
        });

        slider.addEventListener("input", () => {
            setPlaying(false);
            currentFrame = Number(slider.value);
            updateDisplay();
        });

        updateDisplay();

        window.setInterval(() => {
            if (!playing || lastFrame === 0) return;

            currentFrame = (currentFrame + 1) % frames.length;
            updateDisplay();
        }, frameDuration);
    </script>
    """

    frame_duration = max(
        20,
        round(playback_ms / len(frames)),
    )

    html = html.replace(
        "__FRAMES__",
        json.dumps(frames),
    )

    html = html.replace(
        "__FINAL_TIME__",
        json.dumps(float(final_time_s)),
    )

    html = html.replace(
        "__FRAME_DURATION__",
        json.dumps(frame_duration),
    )

    st.components.v1.html(
        html,
        height=210,
        scrolling=False,
    )
