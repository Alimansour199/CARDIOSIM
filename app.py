
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import zipfile

from model import (
    run_simulation,
    PROFILE_CONSTANT,
    PROFILE_GRADUAL,
    PROFILE_PULSE,
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CARDIOSIM | Cardiovascular Simulation",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def calculate_gui_metrics(results):
    """
    Calculate average stroke volume using complete heartbeats
    after the initial 2-second transient.

    Cardiac output = average HR * average stroke volume.
    """

    time = results["time"]
    phase = results["phase"]
    lv_volume = results["LV_volume"]

    start_time = 2.0
    end_time = float(time[-1])

    if end_time <= start_time:
        return {
            "average_stroke_volume": float("nan"),
            "average_HR": float("nan"),
            "cardiac_output": float("nan"),
            "complete_beats": 0
        }

    phase_start = np.interp(start_time, time, phase)
    phase_end = np.interp(end_time, time, phase)

    first_cycle = int(np.ceil(phase_start - 1e-10))
    last_cycle = int(np.floor(phase_end + 1e-10))

    stroke_volumes = []

    for cycle in range(first_cycle, last_cycle):

        t0 = np.interp(cycle, phase, time)
        t1 = np.interp(cycle + 1, phase, time)

        # Only use complete beats inside the selected interval
        if t0 < start_time - 1e-8:
            continue

        if t1 > end_time + 1e-8:
            continue

        indices = np.where(
            (time > t0) & (time < t1)
        )[0]

        volume_values = [
            np.interp(t0, time, lv_volume)
        ]

        volume_values.extend(lv_volume[indices])

        volume_values.append(
            np.interp(t1, time, lv_volume)
        )

        volume_values = np.array(volume_values)

        beat_stroke_volume = (
            np.max(volume_values) - np.min(volume_values)
        )

        stroke_volumes.append(beat_stroke_volume)

    if len(stroke_volumes) > 0:
        average_sv = float(np.mean(stroke_volumes))
    else:
        average_sv = float("nan")

    average_hr = (
        (phase_end - phase_start)
        / (end_time - start_time)
        * 60.0
    )

    cardiac_output = average_hr * average_sv / 1000.0

    return {
        "average_stroke_volume": average_sv,
        "average_HR": float(average_hr),
        "cardiac_output": float(cardiac_output),
        "complete_beats": len(stroke_volumes)
    }


def create_metrics_dataframe(results, gui_metrics):

    """Prepare the detailed numerical analysis table."""

    metrics_data = {

        "Parameter": [
            "Minimum LVP",
            "Maximum LVP",
            "Minimum LAP",
            "Maximum LAP",
            "Minimum Descending Arterial Pressure",
            "Maximum Descending Arterial Pressure",
            "Minimum Ascending Aortic Pressure",
            "Maximum Ascending Aortic Pressure",
            "Minimum Aortic Flow",
            "Maximum Aortic Flow",
            "Minimum LV Volume",
            "Maximum LV Volume",
            "Average Stroke Volume",
            "Cardiac Output",
            "Average Heart Rate",
            "Minimum Heart Rate",
            "Maximum Heart Rate",
            "Complete Heartbeats Used",
            "Total Volume Variation",
            "Relative Volume Variation",
            "Calculated Final Cardiac Phase",
            "Expected Final Cardiac Phase",
            "Phase Difference"
        ],

        "Value": [
            results["LVP_min"],
            results["LVP_max"],
            results["LAP_min"],
            results["LAP_max"],
            results["AP_min"],
            results["AP_max"],
            float(np.min(results["x4"])),
            float(np.max(results["x4"])),
            results["flow_min"],
            results["flow_max"],
            results["LV_volume_min"],
            results["LV_volume_max"],
            gui_metrics["average_stroke_volume"],
            gui_metrics["cardiac_output"],
            gui_metrics["average_HR"],
            results["minimum_HR"],
            results["maximum_HR"],
            gui_metrics["complete_beats"],
            results["volume_variation"],
            results["relative_volume_variation"],
            results["calculated_final_phase"],
            results["expected_final_phase"],
            results["phase_difference"]
        ],

        "Unit": [
            "mmHg",
            "mmHg",
            "mmHg",
            "mmHg",
            "mmHg",
            "mmHg",
            "mmHg",
            "mmHg",
            "mL/s",
            "mL/s",
            "mL",
            "mL",
            "mL",
            "L/min",
            "BPM",
            "BPM",
            "BPM",
            "Beats",
            "mL",
            "%",
            "Cycles",
            "Cycles",
            "Cycles"
        ]
    }

    return pd.DataFrame(metrics_data)


# ============================================================
# 3. CUSTOM DESIGN AND CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #08111f;
    color: #e8f0fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

header {
    background-color: transparent !important;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p, label {
    color: #d0deec;
}

/* Section headings */

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #70e1eb;
    border-left: 4px solid #26c6da;
    padding: 8px 0 8px 14px;
    margin-top: 28px;
    margin-bottom: 18px;
}

/* Information cards */

.info-card {
    background: linear-gradient(145deg, #101d30, #14283c);
    border: 1px solid #28718a;
    border-radius: 14px;
    padding: 20px;
    min-height: 155px;
}

.info-card h3 {
    color: #70e1eb !important;
}

/* Heart animation */

.heart-container {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 15px;
    background: #101d30;
    border: 1px solid #263c54;
    border-radius: 14px;
    min-height: 190px;
}

.heart {
    font-size: 95px;
    display: inline-block;
    animation-name: heartbeat;
    animation-iteration-count: infinite;
    animation-timing-function: ease-in-out;
}

@keyframes heartbeat {
    0%   { transform: scale(1); }
    15%  { transform: scale(1.18); }
    30%  { transform: scale(1); }
    45%  { transform: scale(1.12); }
    60%  { transform: scale(1); }
    100% { transform: scale(1); }
}

/* Simulation form */

div[data-testid="stForm"] {
    background: linear-gradient(145deg, #101d30, #14283c);
    border: 1px solid #28718a;
    border-radius: 16px;
    padding: 22px;
}

/* Select box */

div[data-baseweb="select"] > div {
    background-color: #14283c !important;
    border-color: #28718a !important;
    color: #ffffff !important;
}

div[data-baseweb="select"] * {
    color: #ffffff !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #14283c !important;
}

div[data-baseweb="menu"] * {
    color: #ffffff !important;
}

/* Slider */

div[data-testid="stSlider"] {
    color: #65dce8 !important;
}

/* Buttons */

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #13a9bd, #26c6da);
    color: #06121f !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 20px;
    width: 100%;
    transition: 0.2s;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #64e4ef;
    color: #06121f !important;
}

/* Download buttons */

div.stDownloadButton > button {
    background-color: #14283c;
    color: #69dce8 !important;
    border: 1px solid #28718a;
    border-radius: 10px;
    width: 100%;
}

div.stDownloadButton > button:hover {
    background-color: #1d3c54;
    color: white !important;
    border-color: #69dce8;
}

/* Numerical metric cards */

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #111f32, #14283c);
    border: 1px solid #263c54;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #b8c8dc;
}

div[data-testid="stMetricValue"] {
    color: #65dce8;
}

/* Messages */

div[data-testid="stAlert"] {
    background-color: #14283c !important;
    border: 1px solid #28718a !important;
    border-radius: 12px !important;
}

div[data-testid="stAlert"] p {
    color: #e5f4ff !important;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #14283c;
    border: 1px solid #263c54;
    border-radius: 9px;
    color: #d0deec;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    background-color: #164358 !important;
    color: #70e1eb !important;
}

/* Numerical table */

div[data-testid="stDataFrame"] {
    border: 1px solid #28718a;
    border-radius: 12px;
    overflow: hidden;
}

/* Footer */

.cardiosim-footer {
    background: linear-gradient(120deg, #10243a, #102c40);
    border: 1px solid #24516a;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    color: #b8c8dc;
    line-height: 1.9;
}

.cardiosim-footer strong {
    color: #70e1eb;
    font-size: 22px;
    letter-spacing: 2px;
}

hr {
    border-color: #263c54;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. HEADER
# ============================================================

st.markdown("""
<div style="
    color: #ffffff;
    font-size: 42px;
    font-weight: 800;
    letter-spacing: 3px;
">
    CARDIOSIM
</div>

<div style="
    color: #70e1eb;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 1.5px;
    margin-top: 5px;
">
    MODEL THE HEART. EXPLORE THE RESPONSE.
</div>

<div style="
    color: #d0deec;
    font-size: 14px;
    margin-top: 16px;
    line-height: 1.7;
">
    An interactive cardiovascular simulation platform
    for exploring how different heart-rate profiles
    affect the behavior of the human cardiovascular system.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 5. SIMULATION CONTROL PANEL
# ============================================================

st.markdown(
    '<div class="section-title">01 — Simulation Control Panel</div>',
    unsafe_allow_html=True
)

with st.form("simulation_form"):

    col1, col2 = st.columns([2, 1])

    with col1:

        profile = st.selectbox(
            "Select Heart Rate Profile",
            options=[
                PROFILE_CONSTANT,
                PROFILE_GRADUAL,
                PROFILE_PULSE
            ],
            format_func=lambda x: {
                PROFILE_CONSTANT: "Constant Heart Rate (80 BPM)",
                PROFILE_GRADUAL: "Gradual Increase (60–100 BPM)",
                PROFILE_PULSE: "Temporary Pulse (80–120 BPM)"
            }[x]
        )

    with col2:

        duration = st.slider(
            "Simulation Duration (seconds)",
            min_value=10,
            max_value=60,
            value=60,
            step=5
        )

    descriptions = {
        PROFILE_CONSTANT:
            "A constant heart rate of 80 BPM throughout the simulation.",

        PROFILE_GRADUAL:
            "A smooth increase in heart rate from approximately 60 BPM "
            "toward 100 BPM.",

        PROFILE_PULSE:
            "Heart rate temporarily increases from 80 BPM to 120 BPM "
            "before returning to its baseline."
    }

    st.markdown(
        f"""
        <div style="
            background: #14283c;
            border-left: 4px solid #26c6da;
            border-radius: 8px;
            padding: 14px 18px;
            color: #e5f4ff;
            margin: 12px 0;
        ">
            {descriptions[profile]}
        </div>
        """,
        unsafe_allow_html=True
    )

    run_button = st.form_submit_button(
        "RUN CARDIOVASCULAR SIMULATION"
    )


# ============================================================
# 6. RUN THE SIMULATION
# ============================================================

if run_button:

    try:

        with st.spinner(
            "Running the cardiovascular model... Please wait."
        ):

            results = run_simulation(
                profile=profile,
                duration=float(duration),
                output_points=10001
            )

            st.session_state["simulation_results"] = results

            # Store selected settings
            st.session_state["selected_profile"] = profile
            st.session_state["selected_duration"] = duration

        st.markdown(
            """
            <div style="
                background: #103b36;
                border: 1px solid #239b83;
                border-radius: 10px;
                padding: 13px 18px;
                color: #8ff0ce;
                font-weight: 600;
                margin: 15px 0;
            ">
                ✓ Simulation completed successfully!
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as error:

        st.error(f"Simulation failed: {error}")


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

if "simulation_results" in st.session_state:

    results = st.session_state["simulation_results"]

    # Calculate corrected GUI metrics
    gui_metrics = calculate_gui_metrics(results)

    # Prepare detailed numerical table
    metrics_df = create_metrics_dataframe(
        results,
        gui_metrics
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">02 — Live Heart Simulation</div>',
        unsafe_allow_html=True
    )

    heart_rate_now = results["heart_rate"]

    # Animation speed uses the initial HR
    animation_hr = max(float(heart_rate_now[0]), 1)

    animation_duration = 60.0 / animation_hr

    col_heart, col_info = st.columns([1, 2])

    with col_heart:

        st.markdown(
            f"""
            <div class="heart-container">
                <div class="heart"
                     style="animation-duration: {animation_duration:.3f}s;">
                    ❤️
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            f"Heart animation speed: {animation_hr:.1f} BPM "
            "(initial heart rate)"
        )

    with col_info:

        profile_descriptions = {

            PROFILE_CONSTANT: (
                "Constant Heart Rate",
                "The heart rate remains at 80 BPM throughout "
                "the entire simulation."
            ),

            PROFILE_GRADUAL: (
                "Gradual Heart Rate Increase",
                "The heart rate gradually increases from "
                "approximately 60 BPM toward 100 BPM."
            ),

            PROFILE_PULSE: (
                "Temporary Heart Rate Pulse",
                "The heart rate temporarily increases from "
                "80 BPM to 120 BPM before returning to 80 BPM."
            )
        }

        profile_title, profile_description = profile_descriptions[
            results["profile"]
        ]

        st.markdown(
            '<div class="info-card">',
            unsafe_allow_html=True
        )

        st.markdown(
            f"### SELECTED HEART RATE PROFILE\n\n"
            f"**{profile_title}**\n\n"
            f"{profile_description}"
        )

        st.markdown("---")

        hr1, hr2, hr3 = st.columns(3)

        with hr1:

            st.caption("MINIMUM HR")

            st.markdown(
                f"### {results['minimum_HR']:.1f} BPM"
            )

        with hr2:

            st.caption("AVERAGE HR")

            st.markdown(
                f"### {gui_metrics['average_HR']:.1f} BPM"
            )

        with hr3:

            st.caption("MAXIMUM HR")

            st.markdown(
                f"### {results['maximum_HR']:.1f} BPM"
            )

        st.markdown("---")

        st.caption(
            f"Simulation duration: {results['duration']:.1f} seconds"
        )

        st.caption(
            f"Output points: {results['number_of_points']:,}"
        )

        st.caption(
            f"Numerical solver: {results['solver_method']}"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    # ========================================================
    # 8. IMPORTANT NUMERICAL METRICS
    # ========================================================

    st.markdown(
        '<div class="section-title">03 — Key Simulation Results</div>',
        unsafe_allow_html=True
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:

        st.metric(
            "Maximum LVP",
            f'{results["LVP_max"]:.2f} mmHg'
        )

    with metric2:

        st.metric(
            "Maximum LAP",
            f'{results["LAP_max"]:.2f} mmHg'
        )

    with metric3:

        st.metric(
            "Maximum Aortic Flow",
            f'{results["flow_max"]:.2f} mL/s'
        )

    with metric4:

        st.metric(
            "Average Stroke Volume",
            f'{gui_metrics["average_stroke_volume"]:.2f} mL'
        )

    metric5, metric6, metric7, metric8 = st.columns(4)

    with metric5:

        st.metric(
            "Cardiac Output",
            f'{gui_metrics["cardiac_output"]:.2f} L/min'
        )

    with metric6:

        st.metric(
            "Average HR",
            f'{gui_metrics["average_HR"]:.2f} BPM'
        )

    with metric7:

        st.metric(
            "Minimum HR",
            f'{results["minimum_HR"]:.2f} BPM'
        )

    with metric8:

        st.metric(
            "Maximum HR",
            f'{results["maximum_HR"]:.2f} BPM'
        )

    st.caption(
        f'Average stroke volume is calculated using '
        f'{gui_metrics["complete_beats"]} complete heartbeats '
        f'after the initial 2-second transient.'
    )

    st.caption(
        "Cardiac output is calculated from average heart rate "
        "and average stroke volume."
    )


    # ========================================================
    # 9. GRAPH GENERATION
    # ========================================================

    st.markdown(
        '<div class="section-title">04 — Simulation Graphs</div>',
        unsafe_allow_html=True
    )

    time_values = results["time"]

    def style_graph(ax, title, xlabel, ylabel):

        ax.set_title(
            title,
            color="#eaf6ff",
            fontsize=13,
            fontweight="bold",
            pad=14
        )

        ax.set_xlabel(
            xlabel,
            color="#c1d4e5",
            fontsize=10
        )

        ax.set_ylabel(
            ylabel,
            color="#c1d4e5",
            fontsize=10
        )

        ax.tick_params(
            colors="#b8c8dc",
            labelsize=9
        )

        ax.grid(
            True,
            color="#33465e",
            alpha=0.5,
            linestyle="--"
        )

        ax.set_facecolor("#111f32")

        for spine in ax.spines.values():

            spine.set_color("#33465e")


    def create_graphs():

        figures = {}

        # GRAPH 1: HEART PRESSURES

        fig1, ax1 = plt.subplots(figsize=(10, 4.5))

        fig1.patch.set_facecolor("#08111f")

        ax1.plot(
            time_values,
            results["x1"],
            color="#ff647c",
            linewidth=1.4,
            label="Left Ventricular Pressure"
        )

        ax1.plot(
            time_values,
            results["x2"],
            color="#42c8e8",
            linewidth=1.4,
            label="Left Atrial Pressure"
        )

        style_graph(
            ax1,
            "Heart Pressures",
            "Time (s)",
            "Pressure (mmHg)"
        )

        ax1.legend(
            facecolor="#17283d",
            edgecolor="#33465e",
            labelcolor="white",
            fontsize=9
        )

        fig1.tight_layout()

        figures["Heart Pressures"] = fig1


        # GRAPH 2: ARTERIAL PRESSURES

        fig2, ax2 = plt.subplots(figsize=(10, 4.5))

        fig2.patch.set_facecolor("#08111f")

        ax2.plot(
            time_values,
            results["x3"],
            color="#a78bfa",
            linewidth=1.4,
            label="Descending Arterial Pressure (x3)"
        )

        ax2.plot(
            time_values,
            results["x4"],
            color="#f6b95f",
            linewidth=1.4,
            label="Ascending Aortic Pressure (x4)"
        )

        style_graph(
            ax2,
            "Arterial Pressures",
            "Time (s)",
            "Pressure (mmHg)"
        )

        ax2.legend(
            facecolor="#17283d",
            edgecolor="#33465e",
            labelcolor="white",
            fontsize=9
        )

        fig2.tight_layout()

        figures["Arterial Pressures"] = fig2


        # GRAPH 3: AORTIC BLOOD FLOW

        fig3, ax3 = plt.subplots(figsize=(10, 4.5))

        fig3.patch.set_facecolor("#08111f")

        ax3.plot(
            time_values,
            results["x5"],
            color="#36d6a5",
            linewidth=1.4,
            label="Aortic Blood Flow"
        )

        ax3.axhline(
            0,
            color="#b8c8dc",
            linewidth=0.8,
            linestyle="--"
        )

        style_graph(
            ax3,
            "Aortic Blood Flow",
            "Time (s)",
            "Flow (mL/s)"
        )

        ax3.legend(
            facecolor="#17283d",
            edgecolor="#33465e",
            labelcolor="white",
            fontsize=9
        )

        fig3.tight_layout()

        figures["Aortic Blood Flow"] = fig3


        # GRAPH 4: PRESSURE-VOLUME LOOP

        fig4, ax4 = plt.subplots(figsize=(7, 5))

        fig4.patch.set_facecolor("#08111f")

        ax4.plot(
            results["LV_volume"],
            results["x1"],
            color="#ff647c",
            linewidth=1.2
        )

        style_graph(
            ax4,
            "Left Ventricular Pressure-Volume Loop",
            "Left Ventricular Volume (mL)",
            "Left Ventricular Pressure (mmHg)"
        )

        fig4.tight_layout()

        figures["Pressure-Volume Loop"] = fig4

        return figures


    figures = create_graphs()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Heart Pressures",
        "Arterial Pressures",
        "Aortic Flow",
        "PV Loop"
    ])

    with tab1:

        st.pyplot(
            figures["Heart Pressures"],
            use_container_width=True
        )

        st.caption(
            "Figure 1. Left ventricular and left atrial pressure "
            "variations during the simulation."
        )

    with tab2:

        st.pyplot(
            figures["Arterial Pressures"],
            use_container_width=True
        )

        st.caption(
            "Figure 2. Descending arterial and ascending aortic "
            "pressure variations."
        )

    with tab3:

        st.pyplot(
            figures["Aortic Blood Flow"],
            use_container_width=True
        )

        st.caption(
            "Figure 3. Aortic blood flow variation throughout "
            "the simulation."
        )

    with tab4:

        st.pyplot(
            figures["Pressure-Volume Loop"],
            use_container_width=True
        )

        st.caption(
            "Figure 4. Relationship between left ventricular "
            "pressure and volume."
        )


    # ========================================================
    # 10. DETAILED NUMERICAL ANALYSIS
    # ========================================================

    st.markdown(
        '<div class="section-title">05 — Detailed Numerical Analysis</div>',
        unsafe_allow_html=True
    )

    styled_metrics = (
        metrics_df.style
        .format({"Value": "{:,.5f}"})
        .set_properties(
            **{
                "background-color": "#14283c",
                "color": "#e5f4ff",
                "border-color": "#28718a",
                "padding": "10px"
            }
        )
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#164358"),
                    ("color", "#70e1eb"),
                    ("font-weight", "bold"),
                    ("border-color", "#28718a"),
                    ("padding", "12px")
                ]
            },
            {
                "selector": "tr:hover",
                "props": [
                    ("background-color", "#1d3c54")
                ]
            }
        ])
    )

    st.dataframe(
        styled_metrics,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # 11. DOWNLOAD SIMULATION DATA
    # ========================================================

    st.markdown(
        '<div class="section-title">06 — Download Simulation Data</div>',
        unsafe_allow_html=True
    )

    csv_df = pd.DataFrame({

        "Time (s)": results["time"],

        "Heart Rate (BPM)": results["heart_rate"],

        "LVP (mmHg)": results["x1"],

        "LAP (mmHg)": results["x2"],

        "Descending Arterial Pressure (mmHg)": results["x3"],

        "Ascending Aortic Pressure (mmHg)": results["x4"],

        "Aortic Flow (mL/s)": results["x5"],

        "Cardiac Phase": results["phase"],

        "LV Volume (mL)": results["LV_volume"],

        "Total Volume (mL)": results["total_volume"]

    })

    csv_data = csv_df.to_csv(index=False).encode("utf-8")

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as zip_file:

        # Add CSV simulation results

        zip_file.writestr(
            "simulation_results.csv",
            csv_data
        )

        # Add all four graphs

        for graph_name, figure in figures.items():

            image_buffer = io.BytesIO()

            figure.savefig(
                image_buffer,
                format="png",
                dpi=300,
                bbox_inches="tight",
                facecolor=figure.get_facecolor()
            )

            image_buffer.seek(0)

            safe_name = (
                graph_name.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            zip_file.writestr(
                f"graphs/{safe_name}.png",
                image_buffer.getvalue()
            )

        # Add updated numerical metrics

        zip_file.writestr(
            "simulation_metrics.csv",
            metrics_df.to_csv(index=False)
        )

    zip_buffer.seek(0)

    download_col1, download_col2 = st.columns(2)

    with download_col1:

        st.download_button(
            label="Download CSV Results",
            data=csv_data,
            file_name="cardiosim_results.csv",
            mime="text/csv"
        )

    with download_col2:

        st.download_button(
            label="Download Complete Simulation (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="cardiosim_complete_results.zip",
            mime="application/zip"
        )


    # ========================================================
    # 12. FOOTER
    # ========================================================

    st.markdown("---")

    st.markdown(
        """
        <div class="cardiosim-footer">
            <strong>CARDIOSIM</strong><br>
            Modeling the Human Cardiovascular System<br>
            Differential Equations Project — DE-032<br>
            Numerical simulation using the adaptive RK45 method
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 13. INITIAL SCREEN BEFORE SIMULATION
# ============================================================

else:

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Explore the Cardiovascular System</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>01. Heart Dynamics</h3>
            <p>
                Explore changes in ventricular and atrial
                pressures under different heart-rate conditions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>02. Blood Circulation</h3>
            <p>
                Observe arterial pressure and aortic blood-flow
                responses throughout the simulation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="info-card">
            <h3>03. Model Analysis</h3>
            <p>
                Examine numerical results, the pressure-volume
                loop, and the model's volume conservation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="cardiosim-footer">
            <strong>CARDIOSIM</strong><br>
            Select a heart-rate profile above and run a simulation
            to explore the cardiovascular model.
        </div>
        """,
        unsafe_allow_html=True
    )
