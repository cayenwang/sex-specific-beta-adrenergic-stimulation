import os
import csv
import pickle
from pathlib import Path

import myokit
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ============================================================
# Optional Windows temp-path fix
# ============================================================
SHORT_TMP = Path(r"C:\temp")
try:
    SHORT_TMP.mkdir(exist_ok=True)
    os.environ["TEMP"] = str(SHORT_TMP)
    os.environ["TMP"] = str(SHORT_TMP)
except Exception:
    pass

# ============================================================
# User controls
# ============================================================
MMT_FILE = "Human LV Epi (O'Hara-2011)_Sobie_icalwindow.mmt"

RUN_SIMULATIONS = True
CACHE_FILE = Path("population_ical_axis_cache.pkl")
SUMMARY_CSV = Path("population_ical_axis_summary.csv")

SEED = 42
rng = np.random.default_rng(SEED)

# Population size per sex
N_PER_SEX = 50

# Experimental axes
ISO_LEVELS = [0.0, 1.0]
WINDOW_SHIFTS = [0, 1, 2, 3, 4]
K_O = 5.4  # normokalemia only

# Simulation settings
BCL = 1000
PRE_BEATS = 200
N_BEATS = 1
LOG_INTERVAL = 0.1

PLOT_XMAX = 500
PLOT_YMIN = -95
PLOT_YMAX = 60

# Population sampling settings
# Mean 0, sigma 0.2 in block space, like the uploaded population scripts
POP_PARAMS = [
    "parameters.INa_Block",
    "parameters.INaL_Block",
    "parameters.ICaL_Block",
    "parameters.Ito_Block",
    "parameters.IKr_Block",
    "parameters.IKs_Block",
    "parameters.IK1_Block",
    "parameters.INCX_Block",
    "parameters.IKur_Block",
    "parameters.INaK_Block",
]
POP_MEAN = 0.0
POP_SIGMA = 0.2

# Baseline screening thresholds
RMP_MIN = -60.0
VMAX_MIN = 0.0
END_V_MAX = -60.0
APD_MIN = 150.0
APD_MAX = 500.0

# Sex-specific baseline scaling
SEX_BASE = {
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

TRACE_ALPHA = 1.0
TRACE_LW = 0.8
HIST_BINS = 6

# ============================================================
# Helpers
# ============================================================
def draw_gaussian(mean, sigma):
    return float(rng.normal(mean, sigma))


def make_person(sex, idx):
    person = {
        "person_id": f"{sex}_{idx:03d}",
        "sex": sex,
        "blocks": {},
    }
    for p in POP_PARAMS:
        person["blocks"][p] = draw_gaussian(POP_MEAN, POP_SIGMA)
    return person


def safe_set(sim, name, value):
    try:
        sim.set_constant(name, value)
        return True
    except Exception:
        return False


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


def classify_trace(time, voltage):
    apd90 = get_apd90(time, voltage)

    if np.isnan(apd90):
        return "EAD"
    if voltage[-1] > -50:
        return "EAD"

    above0 = voltage > 0
    crossings_up = np.where(np.diff(above0.astype(int)) == 1)[0]
    if len(crossings_up) > 1:
        return "EAD"

    if apd90 > 350:
        return "Prolonged"

    return "Normal"


def prepare_sim(sex):
    """
    Create one Simulation object per sex and reuse it for all runs.
    """
    model, protocol, _ = myokit.load(MMT_FILE)
    model.set_value("cell.mode", 1)

    # Sex-specific baseline scaling on the model before compilation
    for param, value in SEX_BASE[sex].items():
        model.set_value(param, value)

    protocol = myokit.Protocol()
    protocol.schedule(1, 20, 0.5, BCL, 0)

    return myokit.Simulation(model, protocol)


def build_sims():
    return {sex: prepare_sim(sex) for sex in ["male", "female"]}


def configure_sim(sim, person, iso_level, window_shift):
    """
    Reset and set all constants for one run.
    """
    sim.reset()

    # Population-specific perturbations
    for param, val in person["blocks"].items():
        safe_set(sim, param, val)

    # Experimental axes
    sim.set_constant("parameters.bars", iso_level)
    sim.set_constant("parameters.K_o", K_O)
    sim.set_constant("ical.window_increase", window_shift)


def run_case(sim, person, iso_level, window_shift):
    configure_sim(sim, person, iso_level, window_shift)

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
    status = classify_trace(time[mask], voltage[mask])

    return {
        "time": time,
        "voltage": voltage,
        "apd90": apd90,
        "status": status,
    }


def baseline_screen(sim, person):
    """
    Screen using baseline conditions: ISO=0, shift=0, normokalemia.
    """
    out = run_case(sim, person, iso_level=0.0, window_shift=0)

    if out["time"] is None or out["voltage"] is None:
        return False

    voltage = out["voltage"]
    apd90 = out["apd90"]

    rmp = float(voltage[0])
    vmax = float(np.max(voltage))
    v_end = float(voltage[-1])

    if rmp > RMP_MIN:
        return False
    if vmax < VMAX_MIN:
        return False
    if v_end > END_V_MAX:
        return False
    if not np.isfinite(apd90):
        return False
    if not (APD_MIN <= apd90 <= APD_MAX):
        return False

    return True


def build_population():
    people = {"male": [], "female": []}
    for sex in ["male", "female"]:
        for i in range(N_PER_SEX):
            people[sex].append(make_person(sex, i))
    return people


def run_population():
    sims = build_sims()
    accepted_people = {"male": [], "female": []}

    # Screen until we have N_PER_SEX accepted for each sex
    for sex in ["male", "female"]:
        attempts = 0
        print(f"\nScreening {sex} population...")
        while len(accepted_people[sex]) < N_PER_SEX:
            if attempts > 20 * N_PER_SEX:
                raise RuntimeError(
                    f"Too many failed screening attempts for {sex}. "
                    "Try lowering POP_SIGMA or loosening the screening thresholds."
                )

            candidate = make_person(sex, attempts)
            attempts += 1

            ok = baseline_screen(sims[sex], candidate)
            if ok:
                accepted_people[sex].append(candidate)
                print(f"  accepted {candidate['person_id']} ({len(accepted_people[sex])}/{N_PER_SEX})")
            else:
                print(f"  rejected {candidate['person_id']}")

    records = []
    for sex in ["male", "female"]:
        for person in accepted_people[sex]:
            for iso in ISO_LEVELS:
                for shift in WINDOW_SHIFTS:
                    print(f"Running {person['person_id']} | ISO={iso:.0f} | shift={shift} mV")
                    try:
                        out = run_case(sims[sex], person, iso, shift)
                    except Exception as e:
                        print(f"  failed: {e}")
                        out = {
                            "time": None,
                            "voltage": None,
                            "apd90": float("nan"),
                            "status": "Failed",
                        }

                    records.append({
                        "person_id": person["person_id"],
                        "sex": sex,
                        "iso": iso,
                        "window_shift": shift,
                        "blocks": person["blocks"],
                        "apd90": out["apd90"],
                        "status": out["status"],
                        "time": out["time"],
                        "voltage": out["voltage"],
                    })

    payload = {
        "seed": SEED,
        "config": {
            "N_PER_SEX": N_PER_SEX,
            "ISO_LEVELS": ISO_LEVELS,
            "WINDOW_SHIFTS": WINDOW_SHIFTS,
            "K_O": K_O,
            "POP_MEAN": POP_MEAN,
            "POP_SIGMA": POP_SIGMA,
            "RMP_MIN": RMP_MIN,
            "VMAX_MIN": VMAX_MIN,
            "END_V_MAX": END_V_MAX,
            "APD_MIN": APD_MIN,
            "APD_MAX": APD_MAX,
        },
        "accepted_people": accepted_people,
        "records": records,
    }

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "person_id",
            "sex",
            "iso",
            "window_shift",
            "apd90_ms",
            "status",
        ])
        for r in records:
            writer.writerow([
                r["person_id"],
                r["sex"],
                r["iso"],
                r["window_shift"],
                r["apd90"],
                r["status"],
            ])

    return payload


def load_cache():
    with open(CACHE_FILE, "rb") as f:
        return pickle.load(f)


def group_records(payload):
    grouped = {"male": {}, "female": {}}
    for sex in ["male", "female"]:
        for iso in ISO_LEVELS:
            grouped[sex][iso] = {}
            for shift in WINDOW_SHIFTS:
                grouped[sex][iso][shift] = []

    for r in payload["records"]:
        grouped[r["sex"]][r["iso"]][r["window_shift"]].append(r)

    return grouped

# ============================================================
# Plotting helpers
# ============================================================
def panel_stats(records):
    n = len(records)
    if n == 0:
        return 0, 0.0
    ead_pct = 100.0 * sum(r["status"] == "EAD" for r in records) / n
    return n, ead_pct


def plot_trace_panel(ax, records, color):
    for r in records:
        if r["time"] is None or r["voltage"] is None:
            continue
        ax.plot(r["time"], r["voltage"], color=color, alpha=TRACE_ALPHA, lw=TRACE_LW)

    ax.axhline(0, color="k", lw=0.5, ls=":")
    ax.set_xlim(0, PLOT_XMAX)
    ax.set_ylim(PLOT_YMIN, PLOT_YMAX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([0, 100, 200, 300, 400, 500])


def plot_population_traces(grouped):
    n_shift = len(WINDOW_SHIFTS)
    fig = plt.figure(figsize=(4.0 * n_shift * 2 + 3, 6.2))
    gs = GridSpec(
        2, n_shift * 2 + 1,
        figure=fig,
        width_ratios=[1] * n_shift + [0.15] + [1] * n_shift,
        wspace=0.25,
        hspace=0.30
    )

    fig.text(0.25, 0.96, "Male", ha="center", va="center", fontsize=13, fontweight="bold")
    fig.text(0.75, 0.96, "Female", ha="center", va="center", fontsize=13, fontweight="bold")

    # Top labels for each block
    for i, shift in enumerate(WINDOW_SHIFTS):
        x_m = 0.11 + i * (0.20 / max(1, n_shift - 1)) if n_shift > 1 else 0.25
        x_f = 0.61 + i * (0.20 / max(1, n_shift - 1)) if n_shift > 1 else 0.75
        fig.text(x_m, 0.90, f"ICaL = {shift} mV", ha="center", fontsize=11)
        fig.text(x_f, 0.90, f"ICaL = {shift} mV", ha="center", fontsize=11)

    fig.text(0.03, 0.71, "ISO = 0", rotation=90, va="center", ha="center", fontsize=11)
    fig.text(0.03, 0.31, "ISO = 1", rotation=90, va="center", ha="center", fontsize=11)

    for row, iso in enumerate(ISO_LEVELS):
        for col_idx, shift in enumerate(WINDOW_SHIFTS):
            ax_m = fig.add_subplot(gs[row, col_idx])
            recs_m = grouped["male"][iso][shift]
            plot_trace_panel(ax_m, recs_m, SEX_COLORS["male"])
            if row == 1:
                ax_m.set_xlabel("Time (ms)")
            if col_idx == 0:
                ax_m.set_ylabel("Membrane potential (mV)")
            else:
                ax_m.set_yticklabels([])
            n, ead_pct = panel_stats(recs_m)
            ax_m.text(
                0.03, 0.95,
                f"n={n}\nEAD={ead_pct:.0f}%",
                transform=ax_m.transAxes,
                va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75)
            )

            ax_f = fig.add_subplot(gs[row, col_idx + n_shift + 1])
            recs_f = grouped["female"][iso][shift]
            plot_trace_panel(ax_f, recs_f, SEX_COLORS["female"])
            if row == 1:
                ax_f.set_xlabel("Time (ms)")
            ax_f.set_yticklabels([])
            n, ead_pct = panel_stats(recs_f)
            ax_f.text(
                0.03, 0.95,
                f"n={n}\nEAD={ead_pct:.0f}%",
                transform=ax_f.transAxes,
                va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75)
            )

        # spacer column
        ax_sp = fig.add_subplot(gs[row, n_shift])
        ax_sp.axis("off")

    fig.suptitle(
        "Population action potentials under normokalemia\n"
        "Male left, female right; ICaL shift fixed within each column",
        fontsize=14,
        fontweight="bold",
        y=0.995
    )
    fig.subplots_adjust(top=0.85, left=0.06, right=0.98, bottom=0.08)
    fig.savefig("population_traces_grid.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_apd_histograms(grouped):
    n_shift = len(WINDOW_SHIFTS)
    fig = plt.figure(figsize=(4.0 * n_shift * 2 + 3, 6.2))
    gs = GridSpec(
        2, n_shift * 2 + 1,
        figure=fig,
        width_ratios=[1] * n_shift + [0.15] + [1] * n_shift,
        wspace=0.25,
        hspace=0.30
    )

    fig.text(0.25, 0.96, "Male", ha="center", va="center", fontsize=13, fontweight="bold")
    fig.text(0.75, 0.96, "Female", ha="center", va="center", fontsize=13, fontweight="bold")

    for i, shift in enumerate(WINDOW_SHIFTS):
        x_m = 0.11 + i * (0.20 / max(1, n_shift - 1)) if n_shift > 1 else 0.25
        x_f = 0.61 + i * (0.20 / max(1, n_shift - 1)) if n_shift > 1 else 0.75
        fig.text(x_m, 0.90, f"ICaL = {shift} mV", ha="center", fontsize=11)
        fig.text(x_f, 0.90, f"ICaL = {shift} mV", ha="center", fontsize=11)

    fig.text(0.03, 0.71, "ISO = 0", rotation=90, va="center", ha="center", fontsize=11)
    fig.text(0.03, 0.31, "ISO = 1", rotation=90, va="center", ha="center", fontsize=11)

    for row, iso in enumerate(ISO_LEVELS):
        for col_idx, shift in enumerate(WINDOW_SHIFTS):
            ax_m = fig.add_subplot(gs[row, col_idx])
            vals_m = [r["apd90"] for r in grouped["male"][iso][shift] if np.isfinite(r["apd90"])]
            ax_m.hist(vals_m, bins=HIST_BINS, color=SEX_COLORS["male"], alpha=0.75)
            ax_m.set_xlim(0, 700)
            ax_m.spines["top"].set_visible(False)
            ax_m.spines["right"].set_visible(False)
            if row == 1:
                ax_m.set_xlabel("APD90 (ms)")
            if col_idx == 0:
                ax_m.set_ylabel("Count")
            else:
                ax_m.set_yticklabels([])
            ax_m.text(
                0.03, 0.95,
                f"n={len(vals_m)}",
                transform=ax_m.transAxes,
                va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75)
            )

            ax_f = fig.add_subplot(gs[row, col_idx + n_shift + 1])
            vals_f = [r["apd90"] for r in grouped["female"][iso][shift] if np.isfinite(r["apd90"])]
            ax_f.hist(vals_f, bins=HIST_BINS, color=SEX_COLORS["female"], alpha=0.75)
            ax_f.set_xlim(0, 700)
            ax_f.spines["top"].set_visible(False)
            ax_f.spines["right"].set_visible(False)
            if row == 1:
                ax_f.set_xlabel("APD90 (ms)")
            ax_f.set_yticklabels([])
            ax_f.text(
                0.03, 0.95,
                f"n={len(vals_f)}",
                transform=ax_f.transAxes,
                va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75)
            )

        ax_sp = fig.add_subplot(gs[row, n_shift])
        ax_sp.axis("off")

    fig.suptitle(
        "Population APD90 distributions under normokalemia",
        fontsize=14,
        fontweight="bold",
        y=0.995
    )
    fig.subplots_adjust(top=0.85, left=0.06, right=0.98, bottom=0.08)
    fig.savefig("population_apd_histograms.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_ead_heatmaps(grouped):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for ax, sex in zip(axes, ["male", "female"]):
        grid = np.zeros((len(ISO_LEVELS), len(WINDOW_SHIFTS)))
        for i, iso in enumerate(ISO_LEVELS):
            for j, shift in enumerate(WINDOW_SHIFTS):
                recs = grouped[sex][iso][shift]
                grid[i, j] = 100.0 * sum(r["status"] == "EAD" for r in recs) / max(1, len(recs))

        im = ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=100,
            extent=[
                WINDOW_SHIFTS[0] - 0.5,
                WINDOW_SHIFTS[-1] + 0.5,
                ISO_LEVELS[0] - 0.1,
                ISO_LEVELS[-1] + 0.1,
            ],
        )
        ax.set_title(sex.capitalize(), fontweight="bold")
        ax.set_xlabel("ICaL shift (mV)")
        ax.set_xticks(WINDOW_SHIFTS)
        ax.set_yticks(ISO_LEVELS)
        ax.set_ylabel("ISO level")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.colorbar(im, ax=axes.ravel().tolist(), label="% EAD")
    fig.suptitle(
        "EAD incidence across the population",
        fontsize=14,
        fontweight="bold",
        y=0.995
    )
    fig.subplots_adjust(top=0.85, left=0.08, right=0.92, bottom=0.12)
    fig.savefig("population_ead_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.show()

# ============================================================
# Main
# ============================================================
if RUN_SIMULATIONS or not CACHE_FILE.exists():
    payload = run_population()
else:
    payload = load_cache()

grouped = group_records(payload)

plot_population_traces(grouped)
plot_apd_histograms(grouped)
plot_ead_heatmaps(grouped)