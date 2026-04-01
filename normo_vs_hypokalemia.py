import myokit
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
MMT_FILE = "Human LV Epi (O'Hara-2011)_Sobie_icalwindow.mmt"

# ---------------------------------------------------------------------
# Simulation settings
# ---------------------------------------------------------------------
BCL = 1000
PRE_BEATS = 200
N_BEATS = 1
LOG_INTERVAL = 0.1

# ---------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------
WINDOW_SHIFTS = [0, 1, 2, 3, 4]   # mV full sweep
K_CONDITIONS = {
    "Normokalemia": 5.4,
    "Hypokalemia": 3.5,
}
ISO_LEVELS = [0.0, 1.0]          # 0 = no ISO, 1 = max ISO

# ---------------------------------------------------------------------
# Sex-specific scaling
# ---------------------------------------------------------------------
SEX_SCALING = {
    "male": {
        "ikr.GKr": 0.046,
        "iks.GKs": 0.0034,
        "ik1.GK1": 0.1908,
        "inaca.Gncx": 0.0008,
    },
    "female": {
        "ikr.GKr": 0.046 * 0.79,
        "iks.GKs": 0.0034 * 0.83,
        "ik1.GK1": 0.1908 * 0.86,
        "inaca.Gncx": 0.0008 * 1.15,
    }
}

SEX_COLORS = {
    "male": "#1f77b4",
    "female": "#c2185b",
}

ISO_STYLES = {
    0.0: {"ls": "-", "alpha": 0.40, "lw": 1.2, "label": "ISO = 0"},
    1.0: {"ls": "-", "alpha": 1.00, "lw": 2.4, "label": "ISO = 1"},
}

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def get_apd90(time, voltage):
    rmp = voltage[0]
    vmax = np.max(voltage)
    if vmax - rmp < 50:
        return float("nan")

    v90 = rmp + 0.1 * (vmax - rmp)
    above = voltage > v90

    down = np.where(np.diff(above.astype(int)) == -1)[0]
    if len(down) < 1:
        return float("nan")

    idx = down[0]
    denom = voltage[idx + 1] - voltage[idx]
    if denom == 0:
        return float("nan")

    t_cross = time[idx] + (v90 - voltage[idx]) / denom * (time[idx + 1] - time[idx])

    up = np.where(np.diff(above.astype(int)) == 1)[0]
    t_start = time[up[0]] if len(up) >= 1 else time[0]
    return t_cross - t_start


def run_case(sex, window_shift, iso_level, k_o):
    model, protocol, _ = myokit.load(MMT_FILE)
    model.set_value("cell.mode", 1)

    # Sex-specific conductance scaling
    for param, value in SEX_SCALING[sex].items():
        model.set_value(param, value)

    # ICaL window shift
    model.set_value("ical.window_increase", window_shift)

    protocol = myokit.Protocol()
    protocol.schedule(1, 20, 0.5, BCL, 0)

    sim = myokit.Simulation(model, protocol)

    # Adrenergic tone
    sim.set_constant("parameters.bars", iso_level)

    # Potassium
    sim.set_constant("parameters.K_o", k_o)

    sim.pre(PRE_BEATS * BCL)

    data = sim.run(
        N_BEATS * BCL,
        log=["engine.time", "membrane.V"],
        log_interval=LOG_INTERVAL,
    )

    time = np.array(data["engine.time"])
    time = time - time[0]
    voltage = np.array(data["membrane.V"])

    mask = time < BCL
    apd90 = get_apd90(time[mask], voltage[mask])

    return {
        "time": time,
        "voltage": voltage,
        "apd90": apd90,
    }


# ---------------------------------------------------------------------
# Run simulations
# ---------------------------------------------------------------------
results = {}

print("Running simulations...")
for k_label, k_o in K_CONDITIONS.items():
    results[k_label] = {}
    for ws in WINDOW_SHIFTS:
        results[k_label][ws] = {}
        for sex in ["male", "female"]:
            results[k_label][ws][sex] = {}
            for iso in ISO_LEVELS:
                r = run_case(sex, ws, iso, k_o)
                results[k_label][ws][sex][iso] = r
                print(
                    f"{k_label:>12} | shift={ws} mV | {sex:>6} | ISO={iso:.0f} "
                    f"-> APD90={r['apd90']:.1f} ms"
                )

# ---------------------------------------------------------------------
# Plot: 2 rows (K condition) x 5 cols (window shift)
# Male and female on the same plot
# ISO=0 and ISO=1 overlaid in each panel
# ---------------------------------------------------------------------

# Make the figure shorter
fig, axes = plt.subplots(2, 5, figsize=(20, 5.6), sharex=True, sharey=True)

# Make sure the y-axis is low enough to show the bottom of the AP
YMIN = -110
YMAX = 60

for row, (k_label, k_o) in enumerate(K_CONDITIONS.items()):
    for col, ws in enumerate(WINDOW_SHIFTS):
        ax = axes[row, col]

        for sex in ["male", "female"]:
            sex_color = SEX_COLORS[sex]

            for iso in ISO_LEVELS:
                d = results[k_label][ws][sex][iso]
                st = ISO_STYLES[iso]

                ax.plot(
                    d["time"],
                    d["voltage"],
                    color=sex_color,
                    ls=st["ls"],
                    lw=st["lw"],
                    alpha=st["alpha"],
                    label=f"{sex.capitalize()}, {st['label']}"
                    if (row == 0 and col == 0)
                    else None,
                )

        ax.set_title(f"ICaL shift = {ws} mV", fontweight="bold")
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.set_ylim(YMIN, YMAX)
        ax.set_xlim(0, BCL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if row == 1:
            ax.set_xlabel("Time (ms)")
        if col == 0:
            ax.set_ylabel("Membrane potential (mV)")

# Shared legend
legend_handles = [
    plt.Line2D([0], [0], color=SEX_COLORS["male"], lw=1, ls="-", alpha=0.4, label="Male, ISO = 0"),
    plt.Line2D([0], [0], color=SEX_COLORS["male"], lw=2, ls="-", alpha=1.0, label="Male, ISO = 1"),
    plt.Line2D([0], [0], color=SEX_COLORS["female"], lw=1, ls="-", alpha=0.4, label="Female, ISO = 0"),
    plt.Line2D([0], [0], color=SEX_COLORS["female"], lw=2, ls="-", alpha=1.0, label="Female, ISO = 1"),
]

fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False)
fig.suptitle(
    "Male vs female action potentials under normokalemia and hypokalemia\n"
    "Across ICaL window shifts from 0 to 4 mV",
    fontweight="bold",
    y=0.98,
)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("male_female_k_window_full_sweep.png", dpi=300, bbox_inches="tight")
plt.show()