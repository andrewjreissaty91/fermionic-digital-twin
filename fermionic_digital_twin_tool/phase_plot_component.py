
import json
import streamlit as st


# A browser-side Plotly chart that responds to clicks anywhere
# inside the plotting area, without a selection grid.



HTML = """
<style>
#phase-plot .svg-container {
    position: relative !important;
}

#phase-plot .main-svg {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
}
</style>

<div style="position:relative;width:100%;">
    <button
        id="download-phase"
        type="button"
        style="
            position:absolute;
            top:5px;
            right:10px;
            z-index:20;
            padding:6px 12px;
            border:1px solid #cccccc;
            border-radius:6px;
            background:white;
            color:#333333;
            font-size:12px;
            cursor:pointer;
        "
    >Download PNG</button>

    <div style="
        position:absolute;
        top:5px;
        right:145px;
        z-index:20;
        display:flex;
        gap:5px;
    ">
        <button id="zoom-in-phase" type="button">+</button>
        <button id="zoom-out-phase" type="button">−</button>
        <button id="reset-phase" type="button">Reset view</button>
    </div>

    <div id="phase-playback-status" style="
        position:absolute;
        top:7px;
        left:85px;
        z-index:20;
        background:white;
        font-size:12px;
        color:#555555;
    "></div>

    <div id="phase-plot"
         style="width:100%;height:100%;min-height:620px;"></div>
</div>
"""


JS = r"""
const PLOTLY_URL =
  "https://cdn.plot.ly/plotly-2.35.2.min.js";

let plotlyLoading = null;

const MATHJAX_URL =
  "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js";

let mathjaxLoading = null;

function loadMathJax() {
  if (window.MathJax?.startup?.promise) {
    return window.MathJax.startup.promise;
  }

  if (!mathjaxLoading) {
    mathjaxLoading = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = MATHJAX_URL;

      script.onload = () => {
        if (window.MathJax?.startup?.promise) {
          window.MathJax.startup.promise.then(resolve, reject);
        } else {
          reject(new Error("MathJax did not initialize"));
        }
      };

      script.onerror = () =>
        reject(new Error("Could not load MathJax"));

      document.head.appendChild(script);
    });
  }

  return mathjaxLoading;
}

function loadPlotly() {
  if (window.Plotly) {
    return Promise.resolve(window.Plotly);
  }

  if (!plotlyLoading) {
    plotlyLoading = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = PLOTLY_URL;
      script.onload = () => resolve(window.Plotly);
      script.onerror = () =>
        reject(new Error("Could not load Plotly.js"));
      document.head.appendChild(script);
    });
  }

  return plotlyLoading;
}

export default function(component) {
  const { parentElement, data, setTriggerValue } = component;
  const plot = parentElement.querySelector("#phase-plot");

  const downloadButton =
    parentElement.querySelector("#download-phase");

  const onDownload = () => {
    if (!plot._fullLayout) return;

    window.Plotly.downloadImage(plot, {
      format: "png",
      filename: "fermionic_phase_portrait",
      width: 1200,
      height: 800,
      scale: 2,
    });
  };

  downloadButton.addEventListener("click", onDownload);

  const zoomInButton =
    parentElement.querySelector("#zoom-in-phase");
  const zoomOutButton =
    parentElement.querySelector("#zoom-out-phase");
  const resetButton =
    parentElement.querySelector("#reset-phase");

  
  const zoomPlot = (factor) => {
    setTriggerValue("view_changed", {
      action: factor < 1 ? "in" : "out",
    });
  };


  
  // Send the visible axes to Python after a zoom or pan.
  // A short debounce avoids recomputing the map at
  // every intermediate movement.
  let viewUpdateTimer = null;

  const onViewRelayout = () => {

    if (viewUpdateTimer !== null) {
      clearTimeout(viewUpdateTimer);
    }

    viewUpdateTimer = setTimeout(() => {
      viewUpdateTimer = null;
      if (disposed || !plot._fullLayout) return;

      const xRange = plot._fullLayout.xaxis.range;
      const yRange = plot._fullLayout.yaxis.range;

      if (!xRange || !yRange) return;

      plot.__phaseRequestedView = {
        x: [...xRange],
        y: [...yRange],
      };

      setTriggerValue("view_changed", {
        x: xRange.map(Number),
        y: yRange.map(Number),
      });
    }, 300);
  };


  const onZoomIn = () => zoomPlot(0.75);
  const onZoomOut = () => zoomPlot(1 / 0.75);

  const onReset = () => {
    setTriggerValue("view_changed", {
      action: "reset",
    });
  };

  zoomInButton.onclick = onZoomIn;
  zoomOutButton.onclick = onZoomOut;
  resetButton.onclick = onReset;


  let disposed = false;
  let mouseDown = null;

  const onPointerDown = (event) => {
    mouseDown = {
      x: event.clientX,
      y: event.clientY,
    };
  };

  const onClick = (event) => {
    if (!plot._fullLayout) return;

    // Ignore clicks resulting from dragging or zooming.
    if (mouseDown) {
      const movement = Math.hypot(
        event.clientX - mouseDown.x,
        event.clientY - mouseDown.y
      );
      if (movement > 5) return;
    }

    // The actual rectangle containing the plotted data.
    const rectangle = plot.querySelector(".nsewdrag");
    if (!rectangle) return;

    const bounds = rectangle.getBoundingClientRect();

    const px = event.clientX - bounds.left;
    const py = event.clientY - bounds.top;

    if (
      px < 0 || py < 0 ||
      px > bounds.width || py > bounds.height
    ) {
      return;
    }

    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;

    const x = Number(xAxis.p2d(px).toFixed(3));
    const y = Number(yAxis.p2d(py).toFixed(3));

    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return;
    }

    // Move the orange marker immediately in the browser.
    // No Python round trip is necessary for this step.
    const markerIndex = data.marker_index;

    if (markerIndex >= 0) {
      window.Plotly.restyle(
        plot,
        {
          x: [[x]],
          y: [[y]],
        },
        [markerIndex]
      );
    }

    // Preserve the page position while Streamlit reruns.
    let scroller = plot.parentElement;

    while (scroller && scroller !== document.body) {
      const style = window.getComputedStyle(scroller);

      if (
        scroller.scrollHeight > scroller.clientHeight &&
        /auto|scroll/.test(style.overflowY)
      ) {
        break;
      }

      scroller = scroller.parentElement;
    }

    if (!scroller || scroller === document.body) {
      scroller = document.scrollingElement;
    }

    if (scroller) {
      // Stop any previous scroll restoration.
      if (window.__phaseScrollCleanup) {
        window.__phaseScrollCleanup();
      }

      const savedPosition = scroller.scrollTop;

      const restoreTimer = window.setInterval(() => {
        if (scroller.isConnected) {
          scroller.scrollTop = savedPosition;
        }
      }, 40);

      const cleanup = () => {
        window.clearInterval(restoreTimer);
        window.removeEventListener("wheel", cleanup, true);
        window.removeEventListener("touchstart", cleanup, true);

        if (window.__phaseScrollCleanup === cleanup) {
          window.__phaseScrollCleanup = null;
        }
      };

      window.__phaseScrollCleanup = cleanup;

      // Do not fight deliberate user scrolling.
      window.addEventListener("wheel", cleanup, true);
      window.addEventListener("touchstart", cleanup, true);

      // Allow enough time for the first experiment to render.
      window.setTimeout(cleanup, 5000);
    }

    // Send the selected coordinates back to Streamlit.
    setTriggerValue("clicked", {x, y});
  };

  // Tooltip for the nearest trajectory.
  const hoverTooltip = document.createElement("div");

  hoverTooltip.style.cssText = `
    position:absolute;
    z-index:30;
    display:none;
    pointer-events:none;
    padding:7px 10px;
    background:rgba(255,255,255,0.97);
    border:1px solid #cccccc;
    border-radius:5px;
    box-shadow:0 2px 8px rgba(0,0,0,0.12);
    font-size:12px;
    line-height:1.5;
    color:#333333;
    white-space:nowrap;
  `;

  const plotWrapper = plot.parentElement;
  plotWrapper.appendChild(hoverTooltip);

  const onPointerMove = (event) => {
    if (!plot._fullLayout) return;

    const rectangle = plot.querySelector(".nsewdrag");
    if (!rectangle) return;

    const bounds = rectangle.getBoundingClientRect();
    const px = event.clientX - bounds.left;
    const py = event.clientY - bounds.top;

    if (
      px < 0 || py < 0 ||
      px > bounds.width || py > bounds.height
    ) {
      hoverTooltip.style.display = "none";
      return;
    }

    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;

    let nearest = null;
    let minDistance = 15;

    for (const trace of data.hover_trajectories || []) {
      const xs = trace.x;
      const ys = trace.y;
      const times = trace.times;

      for (let i = 0; i < xs.length - 1; i++) {
        const x1 = xAxis.d2p(xs[i]);
        const y1 = yAxis.d2p(ys[i]);
        const x2 = xAxis.d2p(xs[i + 1]);
        const y2 = yAxis.d2p(ys[i + 1]);

        const dx = x2 - x1;
        const dy = y2 - y1;
        const lengthSquared = dx * dx + dy * dy;

        const fraction = lengthSquared > 0
          ? Math.max(0, Math.min(1,
              ((px - x1) * dx + (py - y1) * dy) /
              lengthSquared
            ))
          : 0;

        const distance = Math.hypot(
          px - (x1 + fraction * dx),
          py - (y1 + fraction * dy)
        );

        if (distance < minDistance) {
          minDistance = distance;

          nearest = {
            name: trace.name,
            x: Number(xs[i]) +
              fraction * (Number(xs[i + 1]) - Number(xs[i])),
            y: Number(ys[i]) +
              fraction * (Number(ys[i + 1]) - Number(ys[i])),
            time: times.length > i + 1
              ? Number(times[i]) +
                fraction * (Number(times[i + 1]) - Number(times[i]))
              : null,
          };
        }
      }
    }

    if (!nearest) {
      hoverTooltip.style.display = "none";
      return;
    }

    hoverTooltip.textContent = "";

    const lines = [
      nearest.name,
      `(ΔN/N, ΔS/(Nk_B)) = (${nearest.x.toFixed(4)}, ${nearest.y.toFixed(4)})`,
    ];

    if (nearest.time !== null) {
      lines.push(`Simulated time: ${nearest.time.toFixed(3)} s`);
    }

    for (const line of lines) {
      const div = document.createElement("div");
      div.textContent = line;
      hoverTooltip.appendChild(div);
    }

    const wrapperBounds = plotWrapper.getBoundingClientRect();

    hoverTooltip.style.left =
      `${event.clientX - wrapperBounds.left + 14}px`;

    hoverTooltip.style.top =
      `${event.clientY - wrapperBounds.top + 14}px`;

    hoverTooltip.style.display = "block";
  };

  const onPointerLeave = () => {
    hoverTooltip.style.display = "none";
  };

  Promise.all([loadPlotly(), loadMathJax()])
    .then(([Plotly]) => {
      if (disposed) return;

      const figure = data.figure;

      
      const config = {
        responsive: true,
        displaylogo: false,
        displayModeBar: false,
        scrollZoom: true,
      };

      // Create the chart only once for this DOM element.
      // On later updates, modify the existing chart in place.
      if (plot._fullLayout) {
        return Plotly.react(
          plot,
          figure.data,
          figure.layout,
          config
        );
      }

      return Plotly.newPlot(
        plot,
        figure.data,
        figure.layout,
        config
      );

    })
    .then(() => {
      if (disposed) return;


      const animation = data.animation;

      if (
        animation &&
        plot.__lastAnimatedRunId !== animation.run_id
      ) {
        plot.__lastAnimatedRunId = animation.run_id;

        const {
            x, y, times, trace_index, final_trace_index
            } = animation;
        const status = parentElement.querySelector(
          "#phase-playback-status"
        );

        const durationMs = 1500;
        const finalTime = times[times.length - 1];
        const initialTime = times[0];

        // Begin with just the initial point.
        window.Plotly.restyle(
          plot,
          {
            x: [[x[0]]],
            y: [[y[0]]],
          },
          [trace_index]
        ).then(() => {
          if (disposed) return;

          let startedAt = null;
          let lastDrawAt = -Infinity;

          const drawFrame = (now) => {
            if (disposed) return;

            if (startedAt === null) {
              startedAt = now;
            }

            const progress = Math.min(
              (now - startedAt) / durationMs,
              1
            );

            if (now - lastDrawAt >= 30 || progress === 1) {
              const simulatedTime =
                initialTime +
                progress * (finalTime - initialTime);

              let index = 0;

              while (
                index < times.length - 1 &&
                times[index + 1] <= simulatedTime
              ) {
                index++;
              }

              const visibleX = x.slice(0, index + 1);
              const visibleY = y.slice(0, index + 1);

              // Interpolate the advancing tip of the curve.
              if (
                index < times.length - 1 &&
                times[index + 1] > times[index]
              ) {
                const fraction =
                  (simulatedTime - times[index]) /
                  (times[index + 1] - times[index]);

                visibleX.push(
                  x[index] + fraction * (x[index + 1] - x[index])
                );
                visibleY.push(
                  y[index] + fraction * (y[index + 1] - y[index])
                );
              }

              window.Plotly.restyle(
                plot,
                {
                  x: [visibleX],
                  y: [visibleY],
                },
                [trace_index]
              );

              status.textContent =
                `Simulated time: ${simulatedTime.toFixed(2)} / ` +
                `${finalTime.toFixed(2)} s · ` +
                `Playback: 1.5 s`;

              lastDrawAt = now;
            }

            if (progress < 1) {
              window.requestAnimationFrame(drawFrame);
            } else {
              // Restore the exact computed trajectory.
              window.Plotly.restyle(
                plot,
                { x: [x], y: [y] },
                [trace_index]
              ).then(() => {
                if (disposed) return;

                // Reveal the final-state star only after
                // the complete trajectory has been drawn.
                if (final_trace_index != null) {
                  window.Plotly.restyle(
                    plot,
                    { visible: true },
                    [final_trace_index]
                  );
                }
              });
            }
          };

          window.requestAnimationFrame(drawFrame);
        });
      }



      plot.addEventListener(
        "pointerdown", onPointerDown, true
      );
      plot.addEventListener(
        "click", onClick, true
      );

      plot.addEventListener("pointermove", onPointerMove);
      plot.addEventListener("pointerleave", onPointerLeave);

    })
    .catch((error) => {
      if (!disposed) {
        plot.textContent = error.message;
      }
    });

  return () => {
    disposed = true;

    if (viewUpdateTimer !== null) {
      clearTimeout(viewUpdateTimer);
    }

    if (typeof plot.removeListener === "function") {
      plot.removeListener(
        "plotly_relayout", onViewRelayout
      );
    }

    downloadButton.removeEventListener("click", onDownload);

    if (zoomInButton.onclick === onZoomIn) {
      zoomInButton.onclick = null;
    }
    if (zoomOutButton.onclick === onZoomOut) {
      zoomOutButton.onclick = null;
    }
    if (resetButton.onclick === onReset) {
      resetButton.onclick = null;
    }

    plot.removeEventListener(
      "pointerdown", onPointerDown, true
    );
    plot.removeEventListener(
      "click", onClick, true
    );

    plot.removeEventListener("pointermove", onPointerMove);
    plot.removeEventListener("pointerleave", onPointerLeave);

    hoverTooltip.remove();
  };
}
"""

_phase_plot = st.components.v2.component(
    name="fermionic_phase_plot",
    html=HTML,
    js=JS,
)

def phase_plot(
    fig,
    on_click,
    on_view_change,
    animate_run_id=None,
):
    # Convert Plotly's NumPy-containing data to ordinary JSON.
    figure_data = json.loads(fig.to_json())

    # Locate the existing orange initial-state marker.
    marker_index = next(
        (
            i for i, trace in enumerate(figure_data["data"])
            if trace.get("name") == "Target (selected) initial state"
        ),
        -1,
    )


    # Supply all trajectories as ordinary arrays for custom hover.
    # This avoids depending on Plotly's internal array format.
    hover_trajectories = []

    for trace in fig.data:
        if (
            trace.name
            and trace.name.startswith("Run ")
            and trace.mode == "lines"
        ):
            hover_trajectories.append({
                "name": trace.name,
                "x": [float(v) for v in trace.x],
                "y": [float(v) for v in trace.y],
                "times": [
                    float(v) for v in trace.customdata
                ],
            })

    animation = None

    if animate_run_id is not None:
        for i, trace in enumerate(fig.data):
            if (
                trace.name
                and trace.name.startswith(
                    f"Run {animate_run_id} ·"
                )
                and trace.mode == "lines"
            ):
                # Find the final-state star for this experiment.
                final_trace_index = next(
                    (
                        j for j, marker in enumerate(fig.data)
                        if (
                            marker.name
                            and marker.name.startswith(f"Run {animate_run_id}:")
                            and marker.name.endswith(" — final")
                        )
                    ),
                    None,
                )

                # Hide only the new run's star before drawing
                # the plot, so it cannot flash on screen.
                if final_trace_index is not None:
                    figure_data["data"][final_trace_index]["visible"] = False

                animation = {
                    "run_id": animate_run_id,
                    "trace_index": i,
                    "final_trace_index": final_trace_index,
                    "x": [float(v) for v in trace.x],
                    "y": [float(v) for v in trace.y],
                    "times": [
                        float(v) for v in trace.customdata
                    ],
                }
                break

    return _phase_plot(
        key="fermionic_phase_plot_widget",
        data={
            "figure": figure_data,
            "marker_index": marker_index,
            "animation": animation,
            "hover_trajectories": hover_trajectories,
        },
        on_clicked_change=on_click,
        on_view_changed_change=on_view_change,
    )
