import myokit
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Model / settings
# ============================================================
MMT_FILE = "Human LV Epi (O'Hara-2011)_Sobie_icalwindow.mmt"

BCL = 1000
PLOT_XMAX = 500
PRE_BEATS = 200
N_BEATS = 1
LOG_INTERVAL = 0.1

ISO_LEVELS = [0.0, 1.0]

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
    },
}

SEX_COLORS = {
    "male": "#1f77b4",
    "female": "#c2185b",
}

# ============================================================
# Helpers
# ============================================================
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


def run_case(sex, iso_level):
    model, protocol, _ = myokit.load(MMT_FILE)
    model.set_value("cell.mode", 1)

    for param, value in SEX_SCALING[sex].items():
        model.set_value(param, value)

    protocol = myokit.Protocol()
    protocol.schedule(1, 20, 0.5, BCL, 0)

    sim = myokit.Simulation(model, protocol)
    sim.set_constant("parameters.bars", iso_level)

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

    return time, voltage, apd90


# ============================================================
# Run simulations
# ============================================================
results = {}

for sex in ["male", "female"]:
    results[sex] = {}
    for iso in ISO_LEVELS:
        t, v, apd = run_case(sex, iso)
        results[sex][iso] = {
            "time": t,
            "voltage": v,
            "apd90": apd,
        }
        print(f"{sex:>6} | ISO={iso:.0f} -> APD90={apd:.1f} ms")

# ============================================================
# Plot: all 4 lines on one graph
# ============================================================
fig, ax = plt.subplots(figsize=(7.5, 2.3))

for sex in ["male", "female"]:
    color = SEX_COLORS[sex]

    for iso in ISO_LEVELS:
        d = results[sex][iso]

        ls = "-"
        lw = 2 if iso == 1 else 1.1
        alpha = 1.0 if iso == 1 else 0.4

        ax.plot(
            d["time"],
            d["voltage"],
            color=color,
            ls=ls,
            lw=lw,
            alpha=alpha,
            label=f"{sex.capitalize()}, ISO={int(iso)}",
        )

# ============================================================
# Formatting
# ============================================================

ax.set_xlabel("Time (ms)")
ax.set_ylabel("Membrane potential (mV)")

ax.set_xlim(0, PLOT_XMAX)
ax.set_ylim(-95, 60)

ax.axhline(0, color="k", lw=0.5, ls=":")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Leave space on RIGHT for legend + stats
fig.subplots_adjust(left=0.1, right=0.75, top=0.82, bottom=0.18)

# Leave the plot area wide
fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.18)

# Legend inside the plot, top-right
ax.legend(
    loc="upper right",
    bbox_to_anchor=(0.98, 0.98),
    bbox_transform=ax.transAxes,
    frameon=True,
    framealpha=0.85,
    facecolor="white",
    edgecolor="none",
    fontsize=9,
)

plt.savefig("figure1_validation_singleplot.png", dpi=150, bbox_inches="tight")
plt.show()