
# ==========================================
# CARDIOSIM - Cardiovascular Simulation Model
# Shared backend for all three HR profiles
# ==========================================

import numpy as np
from scipy.integrate import solve_ivp


# ==========================================
# SECTION 1: MODEL PARAMETERS
# ==========================================

# Compliance parameters
C_S = 1.33
C_LA = 4.40
C_A = 4.40

# Resistance parameters
R_C = 0.0398
R_M = 0.005
R_A = 0.001
R_S = 1.089

# Inertance parameter
L_S = 0.0005

# Ventricular elastance parameters
E_MAX = 2.0
E_MIN = 0.06

# Unstressed ventricular volume
V_0 = 10.0

# Heart rate parameters
HR_BASELINE = 80.0
KAPPA = 2.5

# Initial conditions
INITIAL_CONDITIONS = [
    7.4,    # Left ventricular pressure
    5.0,    # Left atrial pressure
    85.0,   # Descending arterial pressure
    82.0,   # Ascending aortic pressure
    0.0,    # Aortic blood flow
    0.0     # Cardiac phase
]

# Simulation settings
DEFAULT_DURATION = 60.0
OUTPUT_POINTS = 10001

SOLVER_METHOD = "RK45"
MAX_STEP = 0.001
RELATIVE_TOLERANCE = 1e-7
ABSOLUTE_TOLERANCE = 1e-9


# ==========================================
# SECTION 2: HEART RATE PROFILES
# ==========================================

PROFILE_CONSTANT = "constant"
PROFILE_GRADUAL = "gradual"
PROFILE_PULSE = "pulse"


PROFILE_NAMES = {
    PROFILE_CONSTANT: "Constant HR",
    PROFILE_GRADUAL: "Gradual Increase (tanh)",
    PROFILE_PULSE: "Temporary Pulse (sin²)"
}


def heart_rate(t, profile):
    """
    Return heart rate in beats per minute
    according to the selected profile.
    """

    if profile == PROFILE_CONSTANT:

        return HR_BASELINE

    elif profile == PROFILE_GRADUAL:

        return HR_BASELINE + 20.0 * np.tanh(
            0.3 * (t - 20.0)
        )

    elif profile == PROFILE_PULSE:

        if 20.0 <= t <= 40.0:

            return HR_BASELINE + 40.0 * np.sin(
                np.pi * (t - 20.0) / 20.0
            ) ** 2

        else:

            return HR_BASELINE

    else:

        raise ValueError("Unknown heart rate profile.")


def expected_final_phase(profile, duration):
    """
    Calculate the analytical final cardiac phase.
    This is used to validate numerical integration.
    """

    if profile == PROFILE_CONSTANT:

        total_hr_integral = HR_BASELINE * duration

    elif profile == PROFILE_GRADUAL:

        total_hr_integral = (
            HR_BASELINE * duration
            + (20.0 / 0.3) * (
                np.log(np.cosh(0.3 * (duration - 20.0)))
                - np.log(np.cosh(0.3 * (0.0 - 20.0)))
            )
        )

    elif profile == PROFILE_PULSE:

        pulse_end = min(max(duration, 20.0), 40.0)

        pulse_integral = 0.0

        if pulse_end > 20.0:

            pulse_duration = pulse_end - 20.0

            pulse_integral = 40.0 * (
                pulse_duration / 2.0
                - (20.0 / (4.0 * np.pi))
                * np.sin(2.0 * np.pi * pulse_duration / 20.0)
            )

        total_hr_integral = (
            HR_BASELINE * duration + pulse_integral
        )

    else:

        raise ValueError("Unknown heart rate profile.")

    return total_hr_integral / 60.0


# ==========================================
# SECTION 3: VENTRICULAR ELASTANCE
# ==========================================

def elastance(phase):

    # Normalize cardiac phase
    phase_w = phase % 1.0

    # Calculate normalized time
    tau = KAPPA * phase_w

    # Calculate a(tau)
    u = (tau / 0.7) ** 1.9
    a = u / (1.0 + u)

    # Calculate b(tau)
    w = (tau / 1.17) ** 21.9
    b = 1.0 / (1.0 + w)

    # Normalized elastance
    E_n = 1.55 * a * b

    # Actual ventricular elastance
    E = (E_MAX - E_MIN) * E_n + E_MIN

    # Derivative of normalized elastance
    if tau > 1e-12:

        E_n_prime = (E_n / tau) * (
            1.9 * (1.0 - a)
            - 21.9 * (1.0 - b)
        )

    else:

        E_n_prime = 0.0

    return E, E_n_prime


def elastance_derivative(phase, t, profile):

    _, E_n_prime = elastance(phase)

    E_dot = (
        (E_MAX - E_MIN)
        * E_n_prime
        * KAPPA
        * heart_rate(t, profile) / 60.0
    )

    return E_dot


# ==========================================
# SECTION 4: VALVE FLOWS
# ==========================================

def valve_flows(x1, x2, x4):

    # Mitral valve flow
    if x2 >= x1:

        Q_in = (x2 - x1) / R_M

    else:

        Q_in = 0.0

    # Aortic valve flow
    if x1 >= x4:

        Q_out = (x1 - x4) / R_A

    else:

        Q_out = 0.0

    return Q_in, Q_out


# ==========================================
# SECTION 5: CARDIOVASCULAR DIFFERENTIAL EQUATIONS
# ==========================================

def cardiovascular_model(t, X, profile):

    # Unpack the six state variables
    x1, x2, x3, x4, x5, s = X

    # Calculate heart rate
    HR = heart_rate(t, profile)

    # Calculate elastance and its derivative
    E, _ = elastance(s)

    E_dot = elastance_derivative(
        s, t, profile
    )

    # Calculate valve flows
    Q_in, Q_out = valve_flows(x1, x2, x4)

    # Calculate systemic flow
    Q_S = (x3 - x2) / R_S

    # Differential equation 1: Left ventricular pressure
    dx1_dt = (
        E * (Q_in - Q_out)
        + (E_dot / E) * x1
    )

    # Differential equation 2: Left atrial pressure
    dx2_dt = (Q_S - Q_in) / C_LA

    # Differential equation 3: Descending arterial pressure
    dx3_dt = (x5 - Q_S) / C_S

    # Differential equation 4: Ascending aortic pressure
    dx4_dt = (Q_out - x5) / C_A

    # Differential equation 5: Aortic blood flow
    dx5_dt = (
        x4 - x3 - R_C * x5
    ) / L_S

    # Differential equation 6: Cardiac phase
    ds_dt = HR / 60.0

    return [
        dx1_dt,
        dx2_dt,
        dx3_dt,
        dx4_dt,
        dx5_dt,
        ds_dt
    ]


# ==========================================
# SECTION 6: RUN SIMULATION
# ==========================================

def run_simulation(
    profile=PROFILE_CONSTANT,
    duration=DEFAULT_DURATION,
    output_points=OUTPUT_POINTS
):
    """
    Run the cardiovascular model using the
    selected heart rate profile.

    Returns all simulation results and metrics.
    """

    if profile not in PROFILE_NAMES:

        raise ValueError("Invalid heart rate profile.")

    if duration <= 0:

        raise ValueError("Simulation duration must be positive.")

    if output_points < 2:

        raise ValueError("At least two output points are required.")

    # Simulation time
    t_start = 0.0
    t_end = float(duration)

    time_points = np.linspace(
        t_start,
        t_end,
        output_points
    )

    # Solve the six coupled differential equations
    solution = solve_ivp(
        fun=lambda t, X: cardiovascular_model(
            t, X, profile
        ),
        t_span=(t_start, t_end),
        y0=INITIAL_CONDITIONS,
        method=SOLVER_METHOD,
        t_eval=time_points,
        max_step=MAX_STEP,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE
    )

    # Check solver success
    if not solution.success:

        raise RuntimeError(solution.message)

    # Extract calculated results
    time = solution.t

    x1 = solution.y[0]
    x2 = solution.y[1]
    x3 = solution.y[2]
    x4 = solution.y[3]
    x5 = solution.y[4]
    s = solution.y[5]

    # Calculate heart rate over the simulation
    HR_values = np.array([
        heart_rate(t, profile) for t in time
    ])

    # Calculate ventricular elastance
    E_values = np.array([
        elastance(phase)[0] for phase in s
    ])

    # Calculate left ventricular volume
    V_LV = x1 / E_values + V_0

    # Calculate total represented blood volume
    V_total = (
        x1 / E_values
        + V_0
        + C_LA * x2
        + C_S * x3
        + C_A * x4
    )

    # ======================================
    # Calculate validation metrics
    # ======================================

    # Flow after initial transient
    later_indices = time >= 0.1

    later_flow = x5[later_indices]

    # Ventricular volume after initial transient
    steady_indices = time >= 2.0

    steady_volume = V_LV[steady_indices]

    # Total volume conservation
    volume_variation = (
        np.max(V_total) - np.min(V_total)
    )

    relative_variation = (
        volume_variation / np.mean(V_total)
    ) * 100.0

    # Analytical phase validation
    expected_phase = expected_final_phase(
        profile, duration
    )

    calculated_phase = s[-1]

    phase_difference = abs(
        calculated_phase - expected_phase
    )

    # Calculate stroke volume
    if len(steady_volume) > 0:

        stroke_volume = (
            np.max(steady_volume)
            - np.min(steady_volume)
        )

    else:

        stroke_volume = float("nan")

    # ======================================
    # Results dictionary
    # ======================================

    results = {

        # Selected profile
        "profile": profile,
        "profile_name": PROFILE_NAMES[profile],

        # Time and heart rate
        "time": time,
        "heart_rate": HR_values,

        # Six state variables
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "x4": x4,
        "x5": x5,
        "phase": s,

        # Additional calculated variables
        "elastance": E_values,
        "LV_volume": V_LV,
        "total_volume": V_total,

        # Solver information
        "duration": duration,
        "number_of_points": len(time),
        "solver_method": SOLVER_METHOD,

        # Pressure metrics
        "LVP_min": float(np.min(x1)),
        "LVP_max": float(np.max(x1)),
        "LAP_min": float(np.min(x2)),
        "LAP_max": float(np.max(x2)),
        "AP_min": float(np.min(x3)),
        "AP_max": float(np.max(x3)),

        # Flow metrics
        "flow_min": float(np.min(x5)),
        "flow_max": float(np.max(x5)),
        "flow_min_after_0_1s": (
            float(np.min(later_flow))
            if len(later_flow) > 0 else float("nan")
        ),
        "flow_max_after_0_1s": (
            float(np.max(later_flow))
            if len(later_flow) > 0 else float("nan")
        ),

        # Volume metrics
        "LV_volume_min": float(np.min(V_LV)),
        "LV_volume_max": float(np.max(V_LV)),
        "steady_volume_min": (
            float(np.min(steady_volume))
            if len(steady_volume) > 0 else float("nan")
        ),
        "steady_volume_max": (
            float(np.max(steady_volume))
            if len(steady_volume) > 0 else float("nan")
        ),
        "stroke_volume": float(stroke_volume),

        # Volume conservation
        "total_volume_min": float(np.min(V_total)),
        "total_volume_max": float(np.max(V_total)),
        "volume_variation": float(volume_variation),
        "relative_volume_variation": float(relative_variation),

        # Cardiac phase validation
        "calculated_final_phase": float(calculated_phase),
        "expected_final_phase": float(expected_phase),
        "phase_difference": float(phase_difference),

        # HR information
        "minimum_HR": float(np.min(HR_values)),
        "maximum_HR": float(np.max(HR_values)),
        "average_HR": float(np.mean(HR_values))
    }

    return results


# ==========================================
# SECTION 7: CSV DATA PREPARATION
# ==========================================

def get_csv_data(results):

    """
    Prepare numerical results for CSV download.
    """

    return np.column_stack((
        results["time"],
        results["x1"],
        results["x2"],
        results["x3"],
        results["x4"],
        results["x5"],
        results["phase"]
    ))


CSV_COLUMNS = [
    "Time",
    "x1_LVP",
    "x2_LAP",
    "x3_AP",
    "x4_Ao",
    "x5_Flow",
    "Phase"
]
