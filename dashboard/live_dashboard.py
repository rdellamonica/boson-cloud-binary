#!/usr/bin/env python3
"""Live dashboard for a running GravitationalMolecule simulation.

Serves a local web page that re-reads the run folder as it grows, with the
orbit, flux, energy and power diagnostics and a viewer for individual
snapshots (radial profiles and the equatorial slice).

    python dashboard/live_dashboard.py runs                # pick any run
    python dashboard/live_dashboard.py campaign            # runs in task subfolders
    python dashboard/live_dashboard.py runs/Simulation_... # open one run

then open http://127.0.0.1:8050. Run folders are found up to --depth levels
below the given folder. Only NumPy is required; the charts use d3 from
dashboard/assets. Rows are read incrementally, so polling a long run is cheap.
"""

import argparse
import base64
from collections import OrderedDict
import io
import json
import math
import os
import re
import threading
import time
import tempfile
import tomllib
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Tabulated perturbative rates (Tomaselli et al.), shared with the initial-state helpers.
FUNCTIONS_DIR = os.path.join(SCRIPT_DIR, "..", "initial_states", "gravatom", "functions")

SCALAR_FILES = ["t", "energy", "p_bin", "p_bin_inst", "dV_bin_dt", "R_orb",
                "theta_orb", "Omega_orb", "M_1", "q"]
MODE_FILES = ["flux", "energy_flux", "energy_modes", "norms"]
SNAPSHOT_RE = re.compile(r"snapshot_(\d+)\.txt$")


# ----------------------------------------------------------------------------
# Incremental readers
# ----------------------------------------------------------------------------

class GrowingTable:
    """Rows of a whitespace-separated text file that is being appended to.

    Only complete lines are parsed. If the file shrinks (e.g. a resumed run
    cut it back to its last snapshot) the table is re-read from scratch.
    """

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.chunks = []
        self.rows = 0
        self.width = None

    def update(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self.offset:
            self.__init__(self.path)
        if size == self.offset:
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        end = data.rfind(b"\n")
        if end < 0:
            return
        data = data[: end + 1]
        self.offset += len(data)
        block = np.loadtxt(io.BytesIO(data), ndmin=2)
        if block.size == 0:
            return
        if self.width is None:
            self.width = block.shape[1]
        if block.shape[1] != self.width:
            raise ValueError(f"Inconsistent column count in {self.path}")
        self.chunks.append(block)
        self.rows += block.shape[0]
        if len(self.chunks) > 64:
            self.chunks = [np.concatenate(self.chunks)]

    def array(self, n=None):
        if not self.chunks:
            return np.zeros((0, self.width or 1))
        if len(self.chunks) > 1:
            self.chunks = [np.concatenate(self.chunks)]
        a = self.chunks[0]
        return a if n is None else a[:n]


class Run:
    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        with open(os.path.join(folder, "config.toml"), "rb") as f:
            self.config_text = f.read().decode("utf-8", "replace")
        self.config = tomllib.loads(self.config_text)
        self.r = np.loadtxt(os.path.join(folder, "r.txt"))
        with open(os.path.join(folder, "modes.txt")) as f:
            self.modes = [tuple(int(v) for v in line.split(","))
                          for line in f if line.strip()]
        self.setup = run_setup(self.config, self.config_text, self.r, len(self.modes))
        self.tables = {name: GrowingTable(os.path.join(folder, name + ".txt"))
                       for name in SCALAR_FILES + MODE_FILES}
        # Cumulative absorbed (hole 1, hole 2) and pruned mass; absent in older runs.
        self.budget = GrowingTable(os.path.join(folder, "mass_budget.txt"))
        # chi_1, chi_2 and the cumulative absorbed spins; written by dipolar-absorption runs.
        self.spins = GrowingTable(os.path.join(folder, "spins.txt"))
        # Cumulative L_z budget (ionized, torque, absorbed, pruned, damped); absent in older runs.
        self.Lz_budget = GrowingTable(os.path.join(folder, "Lz_budget.txt"))
        # Orbital L_z taken by the sinks per step, the approximate budget's absorbed part.
        self.Lz_abs = GrowingTable(os.path.join(folder, "Lz_absorbed_rate.txt"))
        # Primary's horizon channels (0,0), (1,+1), (1,-1): rates and orbital power (runs with absorption).
        self.horizon = GrowingTable(os.path.join(folder, "horizon_power.txt"))
        # Self-gravity runs: E_self and hole acceleration, level occupations, Auger amplitudes,
        # absorbed mass per horizon channel (see sg_payload).
        self.sg_tables = {name: GrowingTable(os.path.join(folder, name + ".txt"))
                          for name in ("self_gravity", "levels", "auger_probe", "absorbed_channels")}
        self.levels_index = None
        self.snapshot_cache = {}
        self.slice_geometry = {}            # (r_plot, n_grid) -> interpolation tables
        self.payload_cache = OrderedDict()  # finished snapshot payloads, LRU
        self.volume_geometry = {}           # (r_plot, n) -> 3D interpolation tables
        self.volume_cache = OrderedDict()   # finished volume payloads, LRU
        self.projection_cache = {}          # (step, centre) -> masses about a black hole
        self.projection_geometry = {}       # (centre, d, rho_max) -> ProjectionGeometry
        self.rate_history = []  # (wall time, rows) for the step rate
        self.active_log = (None, None)  # ((mtime, size), parsed active_modes.txt)

    def active_modes(self):
        """Changes of the evolved-mode set from active_modes.txt, or None when
        the run was never pruned: (first step of each set, 0/1 flags per set)."""
        path = os.path.join(self.folder, "active_modes.txt")
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (st.st_mtime, st.st_size)
        if self.active_log[0] == key:
            return self.active_log[1]
        steps, flags = [], []
        with open(path) as f:
            for line in f:
                parts = line.split()
                # "step t count flag_0 ... flag_{n-1}"; skip partial lines.
                if len(parts) != 3 + len(self.modes):
                    continue
                try:
                    steps.append(int(parts[0]))
                    flags.append([int(v) for v in parts[3:]])
                except ValueError:
                    continue
        parsed = (np.array(steps, dtype=int), np.array(flags, dtype=bool)) if steps else None
        self.active_log = (key, parsed)
        return parsed

    def update(self):
        for table in self.tables.values():
            table.update()
        self.budget.update()
        self.spins.update()
        self.Lz_budget.update()
        self.Lz_abs.update()
        self.horizon.update()
        for table in self.sg_tables.values():
            table.update()
        rows = min(t.rows for t in self.tables.values())
        now = time.time()
        if not self.rate_history or self.rate_history[-1][1] != rows:
            self.rate_history.append((now, rows))
        self.rate_history = [p for p in self.rate_history if now - p[0] < 600]
        return rows

    def last_modified(self):
        stamps = []
        for name in ("t.txt", "norms.txt"):
            try:
                stamps.append(os.path.getmtime(os.path.join(self.folder, name)))
            except OSError:
                pass
        return max(stamps) if stamps else 0.0

    def snapshot_steps(self):
        try:
            names = os.listdir(os.path.join(self.folder, "psi"))
        except OSError:
            return []
        steps = [int(m.group(1)) for n in names if (m := SNAPSHOT_RE.match(n))]
        return sorted(steps)


RUNS = {}
RUNS_LOCK = threading.Lock()


# ----------------------------------------------------------------------------
# Run setup: every parameter the solver reads (include/Config.hpp), with its
# default when config.toml leaves it out, grouped for the page.
# ----------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def default_dt(cfg):
    """Initial timestep when config.toml leaves dt out: P0 / steps_per_period, as in load_config."""
    get = lambda sec, key, default: (cfg.get(sec, {}) or {}).get(key, default)
    q, R = float(get("binary", "q", 0.001)), float(get("binary", "R", 50.0))
    return 2 * math.pi * math.sqrt(R ** 3 / (1 + q)) / float(get("simulation", "steps_per_period", 50.0))


# (group id, title, icon, rows); a row is (section, key, label, default, unit, hint).
SETUP_SCHEMA = [
    ("binary", "Binary", "orbit", [
        ("binary", "q", "Mass ratio q = M₂/M₁", 0.001, "", "initial value; M₁ = 1"),
        ("binary", "R", "Initial separation R", 50.0, "M", ""),
        ("binary", "counter", "Rotation", False, "", ""),
        ("simulation", "evolve_orbit", "Orbit", False, "", "evolving: R and q follow the back-reaction"),
        ("simulation", "secondary_potential", "Companion", True, "", "off: isolated primary at rest, no companion potential or sink"),
        ("binary", "spin_1", "Spin χ₁", 0.0, "", "initial, along +z"),
        ("binary", "spin_2", "Spin χ₂", 0.0, "", "initial, along +z"),
    ]),
    ("cloud", "Cloud", "cloud", [
        ("atom", "mu", "Coupling α = μM₁", 0.2, "", ""),
        ("atom", "n", "n", 2, "", ""),
        ("atom", "l", "l", 1, "", ""),
        ("atom", "m", "m", 1, "", ""),
        ("atom", "a", "Spin a of M₁", 0.0, "", ""),
        ("atom", "M_c", "Cloud mass M_c", 0.0, "M", "initial"),
    ]),
    ("absorption", "Absorption & boundaries", "target", [
        ("simulation", "absorption", "Absorption", False, "", "s-wave projector at the primary"),
        ("simulation", "dipole_absorption", "Dipolar absorption", False, "", "l = 1 horizon channels, m = ±1"),
        ("simulation", "energy_reference", "CN energy reference", True, "", "steps relative to -μ³/2n², so horizon rates do not depend on dt"),
        ("simulation", "epsilon_smear", "Smearing radius ε_smear", 2.0, "M₁", "radius of the absorber around M₁"),
        ("mask", "L_factor", "Mask start", 1.0, "× L", ""),
        ("mask", "W", "Mask width W", 0.1, "", ""),
        ("mask", "n", "Mask order", 3, "", ""),
        ("cap", "L_factor", "CAP start", 1.0, "× L", "complex absorbing potential"),
        ("cap", "W", "CAP width W", 0.1, "", ""),
        ("cap", "n", "CAP order", 3, "", ""),
    ]),
    ("grid", "Grid & modes", "ruler", [
        ("grid", "N", "Radial points N", 2048, "", ""),
        ("grid", "L", "Box size L", 5000.0, "M", ""),
        ("grid", "type", "Radial grid", "uniform", "", "uniform or stretched"),
        ("grid", "r_core", "Fine region r_core", None, "M", ""),
        ("grid", "stretch", "Stretch factor", 4.0, "", "outer / inner spacing"),
        ("grid", "transition", "Transition width", None, "M", ""),
        ("simulation", "epsilon", "Inner radius r₀", 0.001, "M", "first grid point"),
        ("simulation", "l_max", "l_max", 5, "", ""),
        ("simulation", "r_ex", "Extraction radius r_ex", 1000.0, "M", "fluxes and M_c are measured inside r_ex"),
    ]),
    ("time", "Time stepping", "clock", [
        ("simulation", "dt", "Time step dt", None, "M", ""),
        ("simulation", "num_steps", "Steps", 0, "", "0 means num_periods is used"),
        ("simulation", "num_periods", "Periods", 0, "", "used when num_steps is 0"),
        ("simulation", "save_every", "Save every", 50, "steps", ""),
        ("simulation", "ramp_periods", "Companion ramp-up", 0.0, "orbits", "the companion is switched on over this time"),
        ("simulation", "orbit_delay_periods", "Orbit hold", 0.0, "orbits", "with evolve_orbit, the companion is fully on but the orbit stays fixed for this time after the companion ramp"),
        ("simulation", "orbit_ramp_periods", "Orbit ramp-up", 1.0, "orbits", "with evolve_orbit, the back-reaction on R is switched on over this time after the hold"),
    ]),
    ("self_gravity", "Self-gravity", "atom", [
        ("self_gravity", "enabled", "Self-gravity", True, "", "Newtonian potential of the cloud (Schrödinger–Poisson), isolated hole at the origin"),
        ("self_gravity", "recoil", "Hole recoil", True, "", "free-fall frame of the hole: the cloud feels the field that accelerates the hole"),
        ("self_gravity", "scheme", "Potential in the step", "extrapolated", "", "extrapolated (one solve) or iterated midpoint"),
        ("self_gravity", "l_max", "Multipoles of Φ", -1, "", "-1: 2 l_max"),
        ("self_gravity", "ramp_time", "Switch-on time", 0.0, "M", ""),
        ("self_gravity", "recoil_taper", "Recoil taper", 0.0, "M", "0: none"),
        ("self_gravity", "levels_n_max", "Levels tracked", 5, "", "highest n in levels.txt"),
        ("self_gravity", "measured_reference", "Measured E_ref", True, "", "CN energy reference = initial chemical potential"),
    ]),
    ("numerics", "Numerics", "steps", [
        ("parallel", "threads", "Threads", 0, "", "0 uses every core"),
        ("solver", "preconditioner", "Preconditioner", "radial", "", ""),
    ]),
]
SECTION_TITLES = {"atom_secondary": "Secondary atom (initial data)"}


def run_setup(cfg, text, r, n_modes):
    get = lambda sec, key, default: (cfg.get(sec, {}) or {}).get(key, default)
    used = set()

    def row(sec, key, label, default, unit="", hint=""):
        used.add((sec, key))
        present = isinstance(cfg.get(sec), dict) and key in cfg[sec]
        return {"label": label, "value": _fmt(get(sec, key, default)), "unit": unit, "hint": hint,
                "key": f"{sec}.{key}", "default": not present}

    def derived(label, value, unit="", hint=""):
        return {"label": label, "value": _fmt(value), "unit": unit, "hint": hint, "derived": True}

    q, R0 = float(get("binary", "q", 0.001)), float(get("binary", "R", 50.0))
    mu = float(get("atom", "mu", 0.2))
    n, l, m = (int(get("atom", k, d)) for k, d in (("n", 2), ("l", 1), ("m", 1)))
    counter = bool(get("binary", "counter", False))
    evolving = bool(get("simulation", "evolve_orbit", False))
    alone = no_companion(cfg)
    absorption = bool(get("simulation", "absorption", False))
    smear = float(get("simulation", "epsilon_smear", 2.0))
    dt = float(get("simulation", "dt", default_dt(cfg)))
    steps = int(get("simulation", "num_steps", 0))
    periods = int(get("simulation", "num_periods", 0))
    save_every = int(get("simulation", "save_every", 50))
    L = float(get("grid", "L", 5000.0))
    l_max = int(get("simulation", "l_max", 5))
    P0 = 2 * math.pi * math.sqrt(R0 ** 3 / (1 + q))
    if steps <= 0 and periods > 0 and P0 > 0 and dt > 0:
        steps = int(math.floor(periods * P0 / dt))
    r_c = 1 / mu ** 2
    has_mask, has_cap = isinstance(cfg.get("mask"), dict), isinstance(cfg.get("cap"), dict)
    stretched = str(get("grid", "type", "uniform")) != "uniform"

    groups = []
    for gid, title, icon, spec in SETUP_SCHEMA:
        rows = []
        for sec, key, label, default, unit, hint in spec:
            if sec == "mask" and not has_mask or sec == "cap" and not has_cap:
                used.add((sec, key)); continue
            if gid == "cloud" and key in ("n", "l", "m"):
                used.add((sec, key)); continue
            if sec == "grid" and key in ("r_core", "stretch", "transition") and stretched is False:
                used.add((sec, key)); continue
            rw = row(sec, key, label, default, unit, hint)
            if key == "counter":
                rw["value"] = "counter-rotating" if counter else "co-rotating"
            elif key == "evolve_orbit":
                rw["value"] = (("mass and spin evolving" if evolving else "static") if alone
                               else "evolving" if evolving else "fixed circular")
            elif key == "secondary_potential":
                rw["value"] = "off" if alone else "on"
            elif sec == "grid" and key == "r_core" and rw["default"]:
                rw["value"], rw["hint"] = _fmt(4.0 * n * n / mu ** 2), "default 4n²/μ²; spacing grows beyond it"
            elif sec == "grid" and key == "transition" and rw["default"]:
                rw["value"], rw["hint"] = _fmt(float(get("grid", "r_core", 4.0 * n * n / mu ** 2)) / 4), "default r_core / 4"
            elif sec == "simulation" and key == "dt" and rw["default"]:
                rw["value"], rw["hint"] = _fmt(dt), "initial period / steps_per_period"
            elif sec == "simulation" and key == "num_periods" and int(get(sec, "num_steps", 0)) > 0:
                continue
            elif sec == "simulation" and key == "num_steps" and steps != int(get(sec, key, 0)):
                continue
            rows.append(rw)
        if gid == "binary":
            # R = 0 (a lone hole at the origin) has no orbit and no period.
            rows += [derived("Initial period P₀", P0, "M", "2π √(R³/(1+q))")] if P0 > 0 else []
            rows += ([derived("Primary offset from origin", 0.0, "M", "frame = primary")] if primary_frame(cfg)
                     else [derived("Primary offset from COM", q * R0 / (1 + q), "M", "qR/(1+q)")])
        elif gid == "cloud":
            st = {"label": "Initial state (n, l, m)", "value": f"({n}, {l}, {m})", "unit": "", "hint": "",
                  "key": "atom.n, atom.l, atom.m",
                  "default": not all(isinstance(cfg.get("atom"), dict) and k in cfg["atom"] for k in "nlm")}
            rows.insert(1, st)
            rows += [derived("Bohr radius r_c", r_c, "M", "1/μ²"),
                     derived("Separation R / r_c", R0 / r_c, "", "")]
        elif gid == "absorption":
            if not has_mask and not has_cap:
                rows.append(derived("Outer boundary", "no mask or CAP"))
            if has_mask:
                rows.append(derived("Mask begins at r", float(get("mask", "L_factor", 1.0)) * L, "M"))
            if has_cap:
                rows.append(derived("CAP begins at r", float(get("cap", "L_factor", 1.0)) * L, "M"))
        elif gid == "grid":
            kind = str(get("grid", "type", "uniform"))
            if len(r) > 2 and kind != "uniform":
                d = np.diff(r)
                rows += [derived("Grid spacing dr", f"{d.min():.4g} – {d.max():.4g}", "M", "stretched grid: fine inside r_core, coarse outside")]
            else:
                dr = float(r[1] - r[0]) if len(r) > 1 else L / max(1, int(get("grid", "N", 2048)) - 1)
                rows.append(derived("Grid spacing dr", dr, "M"))
            rows += [
                     derived("Modes evolved", n_modes, "", "from modes.txt")]
        elif gid == "time":
            orbits = P0 > 0 and dt > 0
            rows += [derived("Steps per initial orbit", P0 / dt, "", "P₀ / dt")] if orbits else []
            rows += [derived("Planned duration", steps * dt, "M", f"≈ {steps * dt / P0:.4g} initial orbits" if orbits else ""),
                     derived("Snapshot interval", save_every * dt, "M", f"{steps // max(1, save_every)} snapshots")]
        groups.append({"id": gid, "title": title, "icon": icon, "rows": rows})

    # Anything else in config.toml (initializer settings, new options).
    extra = {}
    for sec, val in cfg.items():
        items = val.items() if isinstance(val, dict) else [(None, val)]
        for key, v in items:
            if (sec, key) in used:
                continue
            extra.setdefault(sec, []).append({"label": key or sec, "value": _fmt(v) if not isinstance(v, (list, dict)) else json.dumps(v),
                                              "unit": "", "hint": "", "key": f"{sec}.{key}" if key else sec, "default": False})
    for sec, rows in extra.items():
        known = {s for g in SETUP_SCHEMA for s, *_ in g[3]}
        title = SECTION_TITLES.get(sec) or (f"Other [{sec}] settings" if sec in known else f"[{sec}]")
        groups.append({"id": "x-" + sec, "title": title, "icon": "info", "rows": rows})

    boundary = "mask" if has_mask else "CAP" if has_cap else None
    badges = [
        {"text": "No companion" if alone else "Counter-rotating" if counter else "Co-rotating", "tone": "accent", "icon": "repeat"},
        {"text": ("Evolving mass and spin" if evolving else "Static hole") if alone
                 else "Evolving orbit" if evolving else "Fixed orbit", "tone": "accent", "icon": "orbit"},
        {"text": f"Absorption · ε_smear = {smear:g}" if absorption else "No absorption",
         "tone": "on" if absorption else "off", "icon": "target"},
        {"text": f"(n, l, m) = ({n}, {l}, {m})", "tone": "plain", "icon": "atom"},
        {"text": f"μ = {mu:g}", "tone": "plain"},
        *([{"text": f"BH at x = {lone_hole_x(cfg):.4g} M", "tone": "plain"}] if alone else [
            {"text": f"q = {q:g}", "tone": "plain"},
            {"text": f"R₀ = {R0:g} M", "tone": "plain"}]),
        {"text": f"l_max = {l_max}", "tone": "plain"},
    ]
    if primary_frame(cfg) and not alone:
        badges.insert(1, {"text": "Primary-centred frame", "tone": "accent", "icon": "orbit"})
    if self_gravity_on(cfg):
        sgc = cfg.get("self_gravity") or {}
        badges.insert(1, {"text": "Self-gravity" + (" · recoil" if sgc.get("recoil", True) else " · no recoil"),
                          "tone": "on", "icon": "atom"})
    if boundary:
        badges.append({"text": boundary.capitalize() if boundary == "mask" else boundary, "tone": "plain", "icon": "aperture"})
    summary = [
        ["Companion", "none"] if alone else ["Rotation", "counter" if counter else "co"],
        ["Hole", "M and χ evolve" if evolving else "static"] if alone else ["Orbit", "evolving" if evolving else "fixed"],
        ["Absorption", f"ε = {smear:g}" if absorption else "off"],
        ["Initial (n, l, m)", f"({n}, {l}, {m})"],
        ["μ", f"{mu:g}"], ["BH at x", f"{lone_hole_x(cfg):.4g}"] if alone else ["q₀", f"{q:g}"], ["Modes", str(n_modes)],
    ]
    if self_gravity_on(cfg):
        summary.insert(0, ["Self-gravity", "recoil" if (cfg.get("self_gravity") or {}).get("recoil", True) else "no recoil"])
    return {"groups": groups, "badges": badges, "summary": summary, "toml": text}


def diag_every(cfg):
    """Steps per diagnostic row ([simulation] diagnostics_every, default 1): row k is
    written by step (k + 1) * diag_every, so snapshot s sits at row s // diag_every - 1."""
    return max(1, int(cfg.get("simulation", {}).get("diagnostics_every", 1)))


def snapshot_row(cfg, step):
    """Diagnostic row of snapshot `step`, or -1 for step 0 (t = 0, no row)."""
    return step // diag_every(cfg) - 1


def get_run(folder):
    folder = os.path.realpath(folder)
    with RUNS_LOCK:
        if folder not in RUNS:
            RUNS[folder] = Run(folder)
        return RUNS[folder]


# ----------------------------------------------------------------------------
# Physics helpers (no sympy/scipy needed)
# ----------------------------------------------------------------------------

def hydrogenic_U(n, l, r, alpha, mu):
    """r * R_nl(r), unit-normalized, for a = 1/(mu alpha)."""
    a = 1.0 / (mu * alpha)
    rho = 2.0 * r / (n * a)
    k, s = n - l - 1, 2 * l + 1
    L_prev, L = np.ones_like(rho), 1.0 + s - rho
    if k == 0:
        L = L_prev
    for j in range(1, k):
        L_prev, L = L, ((2 * j + 1 + s - rho) * L - (j + s) * L_prev) / (j + 1)
    norm = math.sqrt((2.0 / (n * a)) ** 3 * math.factorial(k)
                     / (2 * n * math.factorial(n + l)))
    return r * norm * np.exp(-rho / 2) * rho ** l * L


def Y_equator(l, m):
    """Y_lm(theta = pi/2, phi = 0) with the Condon-Shortley phase."""
    am = abs(m)
    if (l + am) % 2:
        return 0.0
    dfact = lambda x: math.prod(range(x, 0, -2)) if x > 0 else 1
    P = (-1) ** ((l + am) // 2) * dfact(l + am - 1) / dfact(l - am)
    Y = math.sqrt((2 * l + 1) / (4 * math.pi)
                  * math.factorial(l - am) / math.factorial(l + am)) * P
    return Y if m >= 0 else (-1) ** am * Y


def Y_theta(l, m, cos_t):
    """Theta part of Y_lm (Condon-Shortley phase): Y_lm(theta, phi) = Y_theta * exp(i m phi)."""
    am = abs(m)
    sin_t = np.sqrt(np.clip(1.0 - cos_t ** 2, 0.0, None))
    p_mm = (-1) ** am * math.prod(range(2 * am - 1, 0, -2)) * sin_t ** am   # P_m^m
    if l == am:
        P = p_mm
    else:
        p_prev, P = p_mm, cos_t * (2 * am + 1) * p_mm                      # P_{m+1}^m
        for ll in range(am + 2, l + 1):
            p_prev, P = P, ((2 * ll - 1) * cos_t * P - (ll + am - 1) * p_prev) / (ll - am)
    Y = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - am) / math.factorial(l + am)) * P
    return Y if m >= 0 else (-1) ** am * Y


def Y_theta_table(modes, cos_t):
    """Y_theta of every (l, m) in `modes` at cos_t, float32, one row per mode:
    one Legendre recurrence per |m| instead of one per mode."""
    out = np.empty((len(modes), len(cos_t)), dtype=np.float32)
    want = {}
    for i, (l, m) in enumerate(modes):
        want.setdefault(abs(m), []).append((l, m, i))
    sin_t = np.sqrt(np.clip(1.0 - cos_t ** 2, 0.0, None))
    for am, rows in want.items():
        l_top = max(l for l, _, _ in rows)
        P = {am: (-1) ** am * math.prod(range(2 * am - 1, 0, -2)) * sin_t ** am}
        if l_top > am:
            P[am + 1] = cos_t * (2 * am + 1) * P[am]
        for ll in range(am + 2, l_top + 1):
            P[ll] = ((2 * ll - 1) * cos_t * P[ll - 1] - (ll + am - 1) * P[ll - 2]) / (ll - am)
        for l, m, i in rows:
            Y = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - am) / math.factorial(l + am)) * P[l]
            out[i] = Y if m >= 0 else (-1) ** am * Y
    return out


def mass_budget(Mc, ionized, B, M_ref, idx):
    """Fractions of the initial mass inside r_ex: residual, ionized, absorbed, pruned."""
    if not (M_ref > 0):
        return None
    c = lambda a: clean(a, 10)
    out = {"residual": c((Mc / M_ref)[idx]), "ionized": c((ionized / M_ref)[idx])}
    if B is None:
        out["absorbed"] = c(((M_ref - Mc - ionized) / M_ref)[idx])
        out["inferred"] = True
        return out
    absorbed = B[:, 0] + B[:, 1]
    out.update({
        "absorbed": c((absorbed / M_ref)[idx]),
        "absorbed_1": c((B[:, 0] / M_ref)[idx]),
        "absorbed_2": c((B[:, 1] / M_ref)[idx]),
        "pruned": c((B[:, 2] / M_ref)[idx]) if B[:, 2].any() else None,
        "total": c(((Mc + ionized + absorbed + B[:, 2]) / M_ref)[idx]),
        "inferred": False,
    })
    return out


def Lz_budget_series(modes, norms_raw, t, current, mu, N_ref, LB, J, Lz_rate, torque_rate, idx):
    """Signed angular-momentum budget along +z, in units of hbar per initial particle
    (N_ref = initial mass inside r_ex / mu; a pure m = 1 cloud starts at +1).

    With Lz_budget.txt (LB: cumulative ionized, torque, absorbed, pruned, damped,
    accumulated by the solver on each CN step's midpoint) the terms close to the
    linear solver's tolerance: cloud + ionized + absorbed + pruned + damped + binary
    = const, with binary = -torque the L_z the orbit gave the cloud. Older runs
    fall back on the diagnostics (flux at r_ex integrated by the trapezoid rule,
    p_bin_inst / Omega_z, Lz_absorbed_rate), which close only to O(dt).
    J: cumulative spin the holes took through the dipolar channels (None without)."""
    if not (N_ref > 0):
        return None
    m = np.array([mm for _, mm in modes], dtype=float)
    per_mode = norms_raw * m[:, None]
    cloud = per_mode.sum(axis=0)
    if LB is not None:
        ionized, torque, absorbed, pruned, damped = (LB[:, k] for k in range(5))
        exact = True
    else:
        j = (current * m[:, None]).sum(axis=0) / mu
        ionized = j[0] * t[0] + np.concatenate(([0.0], np.cumsum(0.5 * (j[1:] + j[:-1]) * np.diff(t))))
        dt = np.diff(np.concatenate(([0.0], t)))
        torque = np.cumsum(torque_rate * dt)
        absorbed = np.cumsum(Lz_rate * dt) + (J if J is not None else 0.0)
        pruned = damped = np.zeros_like(t)
        exact = False
    binary = -torque
    total = cloud + ionized + absorbed + pruned + damped + binary
    c = lambda a: clean(np.asarray(a)[idx] / N_ref, 10)
    out = {
        "raw": (cloud, ionized, absorbed, binary, pruned + damped),
        "exact": exact,
        "cloud": c(cloud), "ionized": c(ionized), "absorbed": c(absorbed),
        "binary": c(binary) if np.any(torque) else None,
        "pruned": c(pruned) if np.any(pruned) else None,
        "damped": c(damped) if np.any(damped) else None,
        # Kept unrounded: the closure is far below the 10 digits of the terms.
        "drift": clean((total - total[0])[idx] / N_ref, 3),
        "L0": float(total[0] / N_ref),
        "closure": float(np.max(np.abs(total - total[0])) / N_ref),
        "spin": None, "orbital": None,
        "modes": [c(per_mode[i]) if m[i] else None for i in range(len(modes))],
        "by_m": {str(int(v)): c(per_mode[m == v].sum(axis=0)) for v in sorted(set(m)) if v},
    }
    if J is not None and np.any(J):
        out["spin"], out["orbital"] = c(J), c(absorbed - J)
    return out


def orbit_ramp(cfg, t):
    """The solver's weight of the orbital back-reaction at times t (orbit_ramp_factor):
    0 through the companion ramp and the hold, then a smooth step over orbit_ramp_periods."""
    sim, binary = cfg.get("simulation", {}) or {}, cfg.get("binary", {}) or {}
    q0, R0 = float(binary.get("q", 0.001)), float(binary.get("R", 50.0))
    P0 = 2 * math.pi / math.sqrt((1 + q0) / R0 ** 3)
    start = (float(sim.get("ramp_periods", 0.0)) + float(sim.get("orbit_delay_periods", 0.0))) * P0
    width = float(sim.get("orbit_ramp_periods", 1.0)) * P0
    x = np.clip((t - start) / width, 0.0, 1.0) if width > 0 else (t >= start).astype(float)
    return np.where(t < start, 0.0, 3 * x ** 2 - 2 * x ** 3), start


def Lz_ledger(cfg, z_raw, t, R_orb, M_1, q_arr, Omega, p_bin, chi0, J_abs, alone, evolving, idx):
    """Absolute angular momenta along +z in units of M1^2 (G = c = hbar = 1, the units of
    J = chi M^2 and of sum m N_lm): the reservoirs (cloud, orbit, hole spins) and the
    transfers between them and to infinity, for the ledger panel.

    The exchange with the orbit is the exact torque of the binary's potential on the
    cloud (Lz_budget.txt). The orbit as the solver evolves it only feels that torque
    through the phase-averaged p_bin, weighted by the back-reaction ramp (zero while the
    companion ramps in and during the hold); it also loses L to gravitational waves and
    changes with the accreted masses. Those parts are split out so that what the orbit
    actually did can be compared with what the cloud gave it."""
    cloud, ionized, absorbed, binary, lost = z_raw
    sgn = -1.0 if (cfg.get("binary", {}) or {}).get("counter", False) else 1.0
    q0 = float((cfg.get("binary", {}) or {}).get("q", 0.001))
    R0 = float((cfg.get("binary", {}) or {}).get("R", 50.0))
    J = J_abs if J_abs is not None else np.zeros_like(t)
    J0 = chi0[0] + chi0[1] * q0 ** 2
    c = lambda a: clean(np.asarray(a)[idx], 10)
    out = {
        "cloud0": float(cloud[0] + ionized[0] + absorbed[0] + lost[0] + binary[0]),
        "cloud": c(cloud), "ionized": c(ionized), "spin": c(J), "accretion": c(absorbed - J),
        "exchange": c(binary), "lost": c(lost) if np.any(lost) else None,
        "spins0": J0, "spins": c(J0 + J),
        "orbit": None, "alone": alone, "evolving": evolving,
    }
    if alone:
        return out
    L_orb = lambda M1, q, R: sgn * M1 * (q * M1) * np.sqrt(R / (M1 * (1 + q)))
    out["orbit0"] = float(L_orb(1.0, q0, R0))
    if not evolving:
        out["orbit"] = c(np.full_like(t, out["orbit0"]))
        return out
    orbit = L_orb(M_1, q_arr, R_orb)
    # Row k is the end of step k + 1; its orbit update used the previous row's R, masses and p_bin.
    ramp, start = orbit_ramp(cfg, t)
    t_prev = np.concatenate(([0.0], t[:-1]))
    dt = np.clip(t - np.maximum(t_prev, start), 0.0, None)
    prev = lambda a, first: np.concatenate(([first], a[:-1]))
    R_p, M1_p, q_p = prev(R_orb, R0), prev(M_1, 1.0), prev(q_arr, q0)
    Om_p = np.sqrt(M1_p * (1 + q_p) / R_p ** 3)
    p_gw = 32.0 / 5.0 * M1_p ** 4 * q_p ** 2 * M1_p * (1 + q_p) / R_p ** 5
    gw = np.cumsum(-sgn * p_gw / Om_p * ramp * dt)
    feedback = np.cumsum(-prev(p_bin, 0.0) / (sgn * Om_p) * ramp * dt)
    out.update({
        "orbit": c(orbit), "gw": c(gw), "feedback": c(feedback),
        # What the orbit did beyond GW and the cloud's feedback: the accreted masses change
        # L at fixed R (the solver does not move R for them), plus the explicit update's error.
        "orbit_other": c(orbit - out["orbit0"] - gw - feedback),
        "orbit_start": start,
    })
    return out


def tomaselli_rates(n, l, m, mu, q, R0, counter):
    """Perturbative (mass rate, power) from the tabulated functions; None if absent."""
    out = []
    for name, power in (("R", 4), ("P", 6)):
        path = os.path.join(FUNCTIONS_DIR, f"{name}_{n}{l}{m}.csv")
        if not os.path.exists(path):
            return None
        x, F_co, F_counter = np.genfromtxt(path, delimiter=",").T
        F = F_counter if counter else F_co
        out.append(mu ** power * q ** 2 * float(np.interp(mu ** 2 * R0, x, F, left=0, right=0)))
    return out


# ----------------------------------------------------------------------------
# Payloads
# ----------------------------------------------------------------------------

def no_companion(cfg):
    """True for a run with no companion: secondary_potential = false, or q = 0,
    which the solver treats the same way. One hole at rest, no orbit."""
    sim, binary = cfg.get("simulation", {}) or {}, cfg.get("binary", {}) or {}
    try:
        massless = float(binary.get("q", 0.001)) == 0.0
    except (TypeError, ValueError):
        massless = False
    return massless or not bool(sim.get("secondary_potential", True))


def primary_frame(cfg):
    """True for binary.frame = "primary": the origin sits on the primary, the
    companion at R, and a lone hole at the origin."""
    return str((cfg.get("binary", {}) or {}).get("frame", "com")) == "primary"


def lone_hole_x(cfg):
    """Where the solver puts a lone hole: the binary primary's spot, or the origin in the primary frame."""
    binary = cfg.get("binary", {}) or {}
    if primary_frame(cfg):
        return 0.0
    q, R = float(binary.get("q", 0.001)), float(binary.get("R", 50.0))
    return q / (1 + q) * R


def self_gravity_on(cfg):
    """True for a run with the cloud's self-gravity: a [self_gravity] table with enabled not false."""
    sg = cfg.get("self_gravity")
    return isinstance(sg, dict) and bool(sg.get("enabled", True))


def at_origin(cfg):
    """q = 0: the lone primary sits at the origin. Runs from before the solver
    mapped q = 0 to no companion track a massless companion in R_orb and
    theta_orb instead, so for q = 0 those columns are not read."""
    try:
        return float((cfg.get("binary", {}) or {}).get("q", 0.001)) == 0.0
    except (TypeError, ValueError):
        return False


def finite_or_none(value):
    """JSON has no NaN or infinity: such values go out as null."""
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


HORIZON_CHANNELS = ["(0,0)", "(1,+1)", "(1,-1)"]


def horizon_series(H, idx):
    """Per channel (L, m_f) of the primary's horizon, from horizon_power.txt: Ndot_H, the orbital
    power P_H = (m_f - m_i) Omega_z Ndot_H and P_H / (q^2 M_b / M1) (Figs. 5-6 of the notes), with
    r_orb / a0. None when the run has no such file (no absorption, or written before it existed)."""
    if H is None:
        return None
    c = lambda a: clean(a, 9)
    return {
        "channels": HORIZON_CHANNELS,
        "r_a0": c(H[idx, 1]),
        "M_b": c(H[idx, 2]),
        "Ndot": [c(H[idx, 3 + k]) for k in range(3)],
        "P": [c(H[idx, 6 + k]) for k in range(3)],
        "P_norm": [c(H[idx, 9 + k]) for k in range(3)],
    }


def spin_series(Sp, chi0, idx, M_1=None, M_2=None, q0=0.0):
    """Spins of the two holes and the spin angular momentum they absorbed through the
    dipolar channels. None unless the run evolves the spins (see data_payload)."""
    if Sp is None:
        return None
    c = lambda a: clean(a, 12)
    out = {
        "chi_1": c(Sp[idx, 0]), "chi_2": c(Sp[idx, 1]),
        # Change from the configured initial spins, taken before rounding.
        "dchi_1": clean((Sp[:, 0] - chi0[0])[idx]), "dchi_2": clean((Sp[:, 1] - chi0[1])[idx]),
        "J_1": clean(Sp[idx, 2]), "J_2": clean(Sp[idx, 3]),
        "chi_0": [float(chi0[0]), float(chi0[1])],
    }
    if M_1 is not None:
        # Spin angular momenta J = chi M^2 (M1^2 units) and their change from t = 0.
        M_2 = np.zeros_like(M_1) if M_2 is None else M_2
        J1, J2 = Sp[:, 0] * M_1 ** 2, Sp[:, 1] * M_2 ** 2
        out.update({"J_1_tot": c(J1[idx]), "J_2_tot": c(J2[idx]),
                    "dJ_1": clean((J1 - chi0[0])[idx]), "dJ_2": clean((J2 - chi0[1] * q0 ** 2)[idx])})
    return out



def clean(a, digits=7):
    a = np.asarray(a, dtype=float)
    return [None if not math.isfinite(v) else float(f"{v:.{digits}g}") for v in a.ravel()]


def pick(n, max_points, start=0):
    if n - start <= max_points:
        return np.arange(start, n)
    return np.unique(np.linspace(start, n - 1, max_points).round().astype(int))

# ----------------------------------------------------------------------------
# Self-gravity runs: the gravitational Auger test (Foster & Rodd, arXiv:2611.18833)
# ----------------------------------------------------------------------------

# Paper values: |I_G| with the hole's recoil (free-fall frame) and without; I_3 of 322 + 322 -> 211 + X(inf).
AUGER_I_G = {True: 0.0914, False: 0.143}
AUGER_I_3 = 0.02995


def read_levels_index(run):
    """(n, l, m, energy) of every column of levels.txt, from levels_index.txt (written at the start)."""
    if run.levels_index is None:
        path = os.path.join(run.folder, "levels_index.txt")
        try:
            rows = []
            with open(path) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 4 and not line.lstrip().startswith("#"):
                        rows.append((int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])))
            run.levels_index = rows or None
        except OSError:
            return None
    return run.levels_index


def _cumtrapz(y, t):
    return np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))))


def _late_mean(y, t, t_min):
    """Mean of y over [max(t/2, t_min), t] at every row: settles once the start-up transients
    have left the window, and still follows a slow drift."""
    y = np.asarray(y)
    C = _cumtrapz(y, t)
    lo = np.maximum(t / 2.0, t_min)
    i0 = np.clip(np.searchsorted(t, lo), 0, len(t) - 1)
    span = t - t[i0]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (C - C[i0]) / np.where(span > 0, span, np.nan)
    return out


def _rate(cumulative, t, window):
    """d/dt of a cumulative series, averaged over `window` rows (causal boxcar)."""
    c = np.concatenate(([0.0], cumulative))
    tt = np.concatenate(([0.0], t))
    k = np.arange(1, len(c))
    j = np.maximum(k - window, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c[k] - c[j]) / (tt[k] - tt[j])


def _boxcar(y, window):
    c = np.concatenate(([0.0], np.cumsum(np.nan_to_num(y))))
    k = np.arange(1, len(c))
    j = np.maximum(k - window, 0)
    return (c[k] - c[j]) / (k - j)


def auger_two_level(x1, x2, gH, gI, t_end, n_out=400):
    """The paper's two-level model for fractions x = N / N0 (classical seed, N + 1 -> N):
    x1' = -2 gH x1^2 x2 + gI x2^2 x1,  x2' = gH x1^2 x2 - 2 gI x2^2 x1  (g = Gamma_bar N0^2).
    RK4 with steps limited by the fastest relative rate. Returns (t, x1, x2) on n_out points."""
    def f(a, b):
        return -2 * gH * a * a * b + gI * b * b * a, gH * a * a * b - 2 * gI * b * b * a
    ts = np.linspace(0.0, t_end, n_out)
    out1, out2 = [x1], [x2]
    t = 0.0
    for target in ts[1:]:
        while t < target - 1e-12 * t_end:
            r = max(abs(gH) * x1 * x1 + 2 * abs(gI) * x2 * x1, abs(gH) * x1 * x2 + abs(gI) * x2 * x2, 1e-300)
            h = min(target - t, 0.05 / r)
            k1 = f(x1, x2)
            k2 = f(x1 + h / 2 * k1[0], x2 + h / 2 * k1[1])
            k3 = f(x1 + h / 2 * k2[0], x2 + h / 2 * k2[1])
            k4 = f(x1 + h * k3[0], x2 + h * k3[1])
            x1 += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            x2 += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            t += h
        out1.append(x1)
        out2.append(x2)
    return ts, np.array(out1), np.array(out2)


def sg_payload(run, cfg, SG, t, current, norms_raw, energy_raw, modes, idx):
    """Diagnostics of a self-gravity run, sampled at the rows idx. SG holds the raw tables
    self_gravity, levels, auger_probe and absorbed_channels (any may be missing or one row short).
    Particle numbers N are in the solver's normalisation, N0 = M_c / mu."""
    mu = float(cfg["atom"]["mu"])
    sgc = cfg.get("self_gravity") or {}
    recoil = bool(sgc.get("recoil", True))
    ramp = float(sgc.get("ramp_time", 0.0))
    absorption = bool((cfg.get("simulation") or {}).get("absorption", False))
    N0 = float(cfg["atom"].get("M_c", 0.0)) / mu
    if not N0 > 0:
        N0 = float(norms_raw[:, 0].sum())
    rows = len(t)
    nan = np.full(rows, np.nan)

    def table(name, width):
        a = SG.get(name)
        if a is None or a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < width:
            return None
        if a.shape[0] >= rows:
            return a[:rows]
        pad = np.full((rows - a.shape[0], a.shape[1]), np.nan)
        return np.concatenate([a, pad])

    E_tab, P_tab = table("self_gravity", 4), table("auger_probe", 8)
    L_tab, A_tab = table("levels", 1), table("absorbed_channels", 3)
    out = {"recoil": recoil, "absorption": absorption, "N0": N0, "ramp_time": ramp,
           "I_G_paper": AUGER_I_G[recoil], "I_3_paper": AUGER_I_3}
    c = lambda a, d=7: clean(np.asarray(a)[idx], d)

    # Energies per particle: <H>/N is the chemical potential (the self-energy counts twice in it),
    # E/N = (<H> - E_self)/N the conserved energy (inertial frame), E_self/N the self-energy.
    N_raw = norms_raw.sum(axis=0)
    if E_tab is not None:
        E_self = E_tab[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["energy"] = {"lambda": c(energy_raw / N_raw, 9), "E": c((energy_raw - E_self) / N_raw, 9),
                             "E_self": c(E_self / N_raw, 9), "E_self_raw": c(E_self, 9),
                             "E_ref": -0.5 * mu ** 3 / float(cfg["atom"].get("n", 2)) ** 2}
        ax, ay = E_tab[:, 1], E_tab[:, 2]
        out["recoil_acc"] = {"ax": c(ax), "ay": c(ay), "a": c(np.hypot(ax, ay))}
        out["iterations"] = c(E_tab[:, 3], 3)
        it = E_tab[:, 3][np.isfinite(E_tab[:, 3])]
        out["iterations_mean"] = float(it.mean()) if it.size else None

    # Level occupations.
    index = read_levels_index(run)
    if L_tab is not None and index and len(index) == L_tab.shape[1]:
        frac = L_tab / N0
        out["levels"] = {"index": [list(x) for x in index], "frac": [c(frac[:, k]) for k in range(frac.shape[1])],
                         "peak": [finite_or_none(float(np.nanmax(np.abs(frac[:, k])))) if np.isfinite(frac[:, k]).any() else None
                                  for k in range(frac.shape[1])]}

    if P_tab is None:
        return out
    c1, c2, c3 = (P_tab[:, 2 * k] + 1j * P_tab[:, 2 * k + 1] for k in range(3))
    psi0 = P_tab[:, 6] + 1j * P_tab[:, 7]
    N1, N2, N3 = np.abs(c1) ** 2, np.abs(c2) ** 2, np.abs(c3) ** 2
    out["N"] = {"211": c(N1 / N0), "322": c(N2 / N0), "433": c(N3 / N0), "psi0": c(np.abs(psi0) ** 2 / N0)}

    # K = psi_00(0) / (c211^2 c322*): |K|^2 = (alpha mu)^3 q^2 I_G^2 / pi with alpha = q = mu (M1 = 1).
    with np.errstate(divide="ignore", invalid="ignore"):
        K = psi0 / (c1 ** 2 * np.conj(c2))
    K = np.where(np.isfinite(K) & (N2 > 0), K, np.nan)
    scale = math.sqrt(math.pi) / mu ** 4
    good = np.isfinite(K)
    K_avg = np.full(rows, np.nan + 0j)
    if good.sum() > 2:
        Kf = np.where(good, K, 0.0)
        t_min = max(2.0 * ramp, t[np.argmax(good)])
        K_avg = _late_mean(Kf.real, t, t_min) + 1j * _late_mean(Kf.imag, t, t_min)
    I_inst, I_avg = scale * np.abs(K), scale * np.abs(K_avg)
    out["I_G"] = {"inst": c(I_inst, 5), "avg": c(I_avg, 6)}
    last_ok = np.flatnonzero(np.isfinite(I_avg))
    out["I_G_now"] = float(I_avg[last_ok[-1]]) if last_ok.size else None

    # Channel rates in particles per M: X absorbed through the s-wave channel (Auger 211+211 -> 322+X),
    # emitted in (3,3) + (5,3) through r_ex (322+322 -> 211+X), and the dipolar channels.
    window = max(1, rows // 150)
    rates = {}
    if A_tab is not None:
        rates["H"] = _rate(np.nan_to_num(A_tab[:, 0]) / mu, t, window)
        rates["dip_m"] = _rate(np.nan_to_num(A_tab[:, 1]) / mu, t, window)
        rates["dip_p"] = _rate(np.nan_to_num(A_tab[:, 2]) / mu, t, window)
    emit = [modes.index(md) for md in ((3, 3), (5, 3)) if md in modes]
    if emit:
        rates["inf"] = _boxcar(current[emit].sum(axis=0) / mu, window)
    Gamma_I_paper = 2 * math.pi * mu ** 5 * AUGER_I_3 ** 2
    chi = float((cfg.get("binary") or {}).get("spin_1", 0.0))
    A_H = 8 * math.pi * (1 + math.sqrt(max(0.0, 1 - chi * chi)))
    Gamma_H_paper = A_H * mu ** 8 * AUGER_I_G[recoil] ** 2 / math.pi if absorption else 0.0
    N1s, N2s = _boxcar(N1, window), _boxcar(N2, window)
    pred = {"H": Gamma_H_paper * N1s ** 2 * N2s, "inf": Gamma_I_paper * N2s ** 2 * N1s}
    out["rates"] = {k: c(v / N0) for k, v in rates.items()}
    out["rates_paper"] = {k: c(v / N0) for k, v in pred.items()}
    out["rate_window"] = float(t[min(window, rows - 1)] - t[0]) if rows > 1 else None

    # Measured Gamma_bar from the rates, averaged over the late half; the paper's with A_H = 8 pi M r_+.
    meas = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        if "H" in rates:
            g = rates["H"] / (N1s ** 2 * N2s)
            meas["H"] = _late_mean(np.where(np.isfinite(g), g, 0.0), t, 2.0 * ramp)
        if "inf" in rates:
            g = rates["inf"] / (N2s ** 2 * N1s)
            meas["inf"] = _late_mean(np.where(np.isfinite(g), g, 0.0), t, 2.0 * ramp)
    now = lambda a: finite_or_none(float(a[-1])) if a is not None and len(a) else None
    G = {"H_paper": Gamma_H_paper, "inf_paper": Gamma_I_paper,
         "H": now(meas.get("H")), "inf": now(meas.get("inf")), "A_H": A_H}
    out["Gamma"] = G
    out["Gamma_series"] = {k: c(v, 5) for k, v in meas.items()}

    # Time scales now: 322 growth 1/(Gamma_H N1^2), saturation T_SG = 4 Gamma_inf / (3 Gamma_H^2 N1^2).
    N1_now = float(N1s[-1]) if np.isfinite(N1s[-1]) else None
    def scales(gH, gI):
        if not (N1_now and gH and gH > 0):
            return None, None
        grow = 1.0 / (gH * N1_now ** 2)
        tsg = 4 * gI / (3 * gH ** 2 * N1_now ** 2) if gI and gI > 0 else None
        return grow, tsg
    out["T"] = {"paper": scales(Gamma_H_paper, Gamma_I_paper),
                "measured": scales(G["H"], G["inf"] if G["inf"] and G["inf"] > 0 else Gamma_I_paper),
                "t_now": float(t[-1])}

    # The paper's two-level evolution from the run's initial occupations.
    if absorption and np.isfinite(N1[0]) and np.isfinite(N2[0]) and N2[0] > 0 and t[-1] > 0:
        ts, x1, x2 = auger_two_level(N1[0] / N0, N2[0] / N0, Gamma_H_paper * N0 ** 2, Gamma_I_paper * N0 ** 2, float(t[-1]))
        out["two_level"] = {"t": clean(ts, 9), "x1": clean(x1), "x2": clean(x2)}
    return out


def data_payload(run, window_orbits, max_points):
    with run.lock:
        rows = run.update()
        cfg = run.config
        mu = cfg["atom"]["mu"]
        q0 = cfg["binary"]["q"]
        counter = cfg["binary"].get("counter", False)
        evolving = cfg["simulation"].get("evolve_orbit", False)
        alone = no_companion(cfg)
        # Ionization is shown per q^2 of the binary; a lone hole has no q to scale by.
        scale = 1.0 if alone else q0 ** 2
        n0, l0, m0 = cfg["atom"].get("n", 2), cfg["atom"].get("l", 1), cfg["atom"].get("m", 1)
        modes = run.modes
        initial = (l0, m0)
        info = {
            "folder": run.folder,
            "name": os.path.basename(run.folder),
            "rows": rows,
            # Steps done: each diagnostic row stands for diagnostics_every steps.
            "diagnostics_every": diag_every(cfg),
            "steps_done": rows * diag_every(cfg),
            "modes": [list(md) for md in modes],
            "initial_mode": list(initial),
            "evolving": evolving,
            "alone": alone,
            "self_gravity": self_gravity_on(cfg) or os.path.exists(os.path.join(run.folder, "auger_probe.txt")),
            "mu": mu, "q0": q0, "n0": n0,
            "save_every": cfg["simulation"].get("save_every"),
            "dt": cfg["simulation"].get("dt", default_dt(cfg)),
            "num_steps": cfg["simulation"].get("num_steps"),
            "num_periods": cfg["simulation"].get("num_periods"),
            "last_modified": run.last_modified(),
            "now": time.time(),
            "snapshots": run.snapshot_steps(),
            "setup": run.setup,
        }
        hist = run.rate_history
        if len(hist) >= 2 and hist[-1][0] > hist[0][0]:
            info["steps_per_min"] = 60 * diag_every(cfg) * (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])
        if rows < 2:
            return {"info": info, "ready": False}

        T = {k: run.tables[k].array(rows) for k in SCALAR_FILES}
        S = {k: run.tables[k].array(rows).T for k in MODE_FILES}
        B = run.budget.array()
        B = B[:rows] if B.shape[0] >= rows and B.shape[1] >= 3 else None
        # The spins only change when the masses do: with dipolar absorption (spins.txt)
        # on an evolving orbit. On a fixed orbit they stay at their configured values.
        Sp = run.spins.array() if evolving and run.spins.rows else None
        if Sp is not None:
            Sp = Sp[:rows] if Sp.shape[0] >= rows and Sp.shape[1] >= 4 else None
        chi0 = (float(cfg["binary"].get("spin_1", 0.0)), float(cfg["binary"].get("spin_2", 0.0)))
        LB = run.Lz_budget.array()
        LB = LB[:rows] if LB.shape[0] >= rows and LB.ndim == 2 and LB.shape[1] >= 5 else None
        Sp_all = run.spins.array()
        J_abs = (Sp_all[:rows, 2] + Sp_all[:rows, 3]
                 if Sp_all.ndim == 2 and Sp_all.shape[0] >= rows and Sp_all.shape[1] >= 4 else None)
        Hz = run.horizon.array()
        Hz = Hz[:rows] if Hz.ndim == 2 and Hz.shape[0] >= rows and Hz.shape[1] >= 12 else None
        Lz_rate = run.Lz_abs.array()
        Lz_rate = Lz_rate[:rows, 0] if Lz_rate.ndim == 2 and Lz_rate.shape[0] >= rows else np.zeros(rows)
        self_gravity = self_gravity_on(cfg) or run.sg_tables["auger_probe"].rows > 0
        SG = {k: tb.array() for k, tb in run.sg_tables.items()} if self_gravity else None

    t = T["t"][:, 0]
    R_orb = T["R_orb"][:, 0]
    Omega = T["Omega_orb"][:, 0]
    M_1 = T["M_1"][:, 0]
    q_arr = T["q"][:, 0]
    theta = T["theta_orb"][:, 0]
    if at_origin(cfg):
        R_orb, theta, Omega = np.zeros_like(R_orb), np.zeros_like(theta), np.zeros_like(Omega)
    energy = T["energy"][:, 0] * mu
    current, T_tr, energy_modes, norms_raw = S["flux"], S["energy_flux"], S["energy_modes"] * mu, S["norms"]

    Mc_raw = norms_raw.sum(axis=0)
    # eps = E/N is the energy per particle; current/mu is the number flux.
    eps = energy / mu / Mc_raw
    mass_flux = (mu + eps) / mu * current / Mc_raw
    energy_flux = (T_tr + eps * current / mu) / Mc_raw
    # Power the binary must supply to sustain the ionization seen at r_ex:
    # outgoing energy flux plus the binding energy carried off, P = -sum(T + eps*J),
    # with eps = E/N the energy per particle and J = j/mu the number flux.
    # T is already a physical energy flux (get_energy_flux divides by mu).
    p_ion = -(T_tr.sum(axis=0) + (energy / mu) / Mc_raw * current.sum(axis=0) / mu)
    norms = norms_raw * mu
    Mc = norms.sum(axis=0)

    # Mass budget inside r_ex: what is left, what crossed r_ex (the time integral
    # of the mass flux sum_lm Im(U* dU/dr), trapezoid rule from t = 0), what the
    # sinks absorbed and what pruning dropped, as fractions of the initial mass
    # inside r_ex. Without mass_budget.txt (older runs) the absorbed part is
    # inferred as the remainder.
    J = current.sum(axis=0)
    ionized = J[0] * t[0] + np.concatenate(([0.0], np.cumsum(0.5 * (J[1:] + J[:-1]) * np.diff(t))))
    if B is not None:
        absorbed_1, absorbed_2, pruned_mass = B[:, 0], B[:, 1], B[:, 2]
        M_ref = Mc[0] + ionized[0] + absorbed_1[0] + absorbed_2[0] + pruned_mass[0]
    else:
        M_ref = Mc[0] + ionized[0]

    # The binary's torque on the cloud, p_bin_inst / Omega_z (approximate budget only).
    Omega_z = -Omega if counter else Omega
    with np.errstate(divide="ignore", invalid="ignore"):
        torque_rate = np.where(Omega_z != 0, T["p_bin_inst"][:, 0] / np.where(Omega_z != 0, Omega_z, 1.0), 0.0)
    if alone:
        torque_rate = np.zeros_like(t)

    P_last = 2 * math.pi / Omega[-1] if Omega[-1] > 0 else float("nan")

    # Time of each snapshot: step s ends at diagnostic row s // diagnostics_every - 1 (step 0 is t = 0).
    info["snapshot_t"] = [0.0 if s == 0 else float(t[snapshot_row(cfg, s)])
                          if 0 <= snapshot_row(cfg, s) < len(t) else None
                          for s in info["snapshots"]]

    # Mode selection: drop the initial mode, and drop modes
    # whose mean energy flux is below 1/500 of the total's.
    idx_init = modes.index(initial) if initial in modes else -1
    ef_total_mean = abs(np.mean(energy_flux.sum(axis=0)))
    selected = [i for i in range(len(modes)) if i != idx_init
                and abs(np.mean(energy_flux[i])) >= ef_total_mean / 500]
    others = [i for i in range(len(modes)) if i != idx_init]
    total_mass_flux = mass_flux[selected].sum(axis=0) if selected else np.zeros_like(t)
    total_energy_flux = energy_flux[others].sum(axis=0)

    # Radiative / bound split over the last 25 orbits.
    t_mean = t[-1] - 25 * P_last if math.isfinite(P_last) else t[0]
    i_mean = int(np.searchsorted(t, t_mean))
    i_mean = min(i_mean, len(t) - 1)
    radiative = [list(modes[k]) for k in range(len(modes)) if np.mean(energy_modes[k][i_mean:]) > 0]

    start = 0
    if window_orbits > 0 and math.isfinite(P_last):
        start = int(np.searchsorted(t, t[-1] - window_orbits * P_last))
    idx = pick(len(t), max_points, start)

    alpha = mu  # M = 1
    levels = [{"n": n, "E": -mu * alpha ** 2 / (2 * n ** 2)} for n in range(1, 7)]
    eps_b = -mu * alpha ** 2 / (2 * n0 ** 2)
    theory = None if alone else tomaselli_rates(n0, l0, m0, mu, q0, R_orb[0], counter)

    with np.errstate(divide="ignore", invalid="ignore"):
        e_per_mode = energy_modes / norms

    # Evolved modes with pruning. Diagnostic row k is written by step (k + 1) * diagnostics_every,
    # and a logged set is in effect from its step on.
    pruning = None
    log = run.active_modes()
    if log is not None:
        change_steps, sets = log
        which = np.searchsorted(change_steps, (np.asarray(idx) + 1) * diag_every(cfg), side="right") - 1
        active = sets[np.clip(which, 0, None)]
        active[which < 0] = True  # rows before the first entry: every mode
        pruning = {
            "count": [int(c) for c in active.sum(axis=1)],
            # Mode i is drawn at height y_i where active and left out elsewhere.
            "active": [[True if a else None for a in active[:, i]] for i in range(len(modes))],
            "now": int(sets[-1].sum()), "total": len(modes),
            "changes": int(len(change_steps)),
            "ever": int(sets.any(axis=0).sum()),
        }

    Lz = Lz_budget_series(modes, norms_raw, t, current, mu, M_ref / mu, LB, J_abs, Lz_rate, torque_rate, idx)
    if Lz is not None:
        Lz["ledger"] = Lz_ledger(cfg, Lz.pop("raw"), t, R_orb, M_1, q_arr, Omega, T["p_bin"][:, 0], chi0,
                                 J_abs, alone, evolving, idx)
        Lz["N_ref"] = float(M_ref / mu)

    series = {
        "t": clean(t[idx], 10),
        "R": clean(R_orb[idx], 9),
        "Omega": clean(Omega[idx], 10),
        "t_over_P": clean(t[idx] / P_last, 9) if math.isfinite(P_last) else None,
        "mass_flux": [clean(-mass_flux[i][idx] / scale) for i in range(len(modes))],
        "energy_flux": [clean(energy_flux[i][idx] / scale) for i in range(len(modes))],
        "total_mass_flux": clean(-total_mass_flux[idx] / scale),
        "total_energy_flux": clean(total_energy_flux[idx] / scale),
        "p_bin_inst": clean(T["p_bin_inst"][idx, 0]),
        "p_bin": clean(T["p_bin"][idx, 0]),
        "p_out": clean(p_ion[idx]),
        # Quadrupole GW power of the circular binary, (32/5) M1^2 M2^2 (M1 + M2) / R^5,
        # the same formula the solver uses for the GW decay of R.
        "p_gw": None if alone else clean((32.0 / 5.0 * M_1 ** 4 * q_arr ** 2 * M_1 * (1 + q_arr) / R_orb ** 5)[idx]),
        "M_1": clean(M_1[idx], 10),
        # A lone hole's mass moves by ~1e-9 of M: send the change, which 10 digits would lose.
        "dM_1": clean((M_1 - M_1[0])[idx]) if alone else None,
        "M_2": None if alone else clean((q_arr * M_1)[idx], 10),
        "M_c": clean(Mc[idx], 10),
        "budget": mass_budget(Mc, ionized, B, M_ref, idx),
        "spins": spin_series(Sp, chi0, idx, M_1, None if alone else q_arr * M_1, 0.0 if alone else q0),
        "horizon": horizon_series(Hz, idx),
        "Lz": Lz,
        "q": None if alone else clean(q_arr[idx], 10),
        "norms": [clean(norms[i][idx]) for i in range(len(modes))],
        "fractions": [clean((norms[i] / Mc)[idx]) for i in range(len(modes))],
        "E_s": clean((energy / Mc)[idx]),
        "E_modes": [clean(e_per_mode[i][idx]) for i in range(len(modes))],
        "sg": sg_payload(run, cfg, SG, t, current, norms_raw, T["energy"][:, 0], modes, idx) if SG is not None else None,
    }

    latest = {
        "t": float(t[-1]), "R": float(R_orb[-1]), "Omega": float(Omega[-1]),
        "P": P_last, "M_c": float(Mc[-1]), "M_c0": float(Mc[0]),
        "M_1": float(M_1[-1]), "q": float(q_arr[-1]), "theta": float(theta[-1]),
        "p_bin": float(T["p_bin"][-1, 0]),
        "total_mass_flux": float(-total_mass_flux[-1] / scale),
        "total_energy_flux": float(total_energy_flux[-1] / scale),
    }
    latest = {k: finite_or_none(v) for k, v in latest.items()}

    return {
        "info": info, "ready": True, "series": series, "latest": latest,
        "selected": selected, "others": others, "radiative": radiative,
        "levels": levels, "eps_b": eps_b, "pruning": pruning,
        "theory": None if theory is None else {
            "mass": theory[0] / scale, "power": -theory[1] / scale},
    }


def scalar_payload(payload):
    """The data payload without per-mode series: what the Compare tab draws for each run."""
    if not payload.get("ready"):
        return payload
    series = {k: v for k, v in payload["series"].items()
              if not (isinstance(v, list) and v and isinstance(v[0], list))}
    if series.get("sg"):
        series["sg"] = {k: series["sg"].get(k) for k in ("N", "I_G")}
    info = {k: payload["info"].get(k) for k in ("folder", "name", "evolving", "alone", "self_gravity", "mu", "q0", "n0", "rows", "snapshots", "snapshot_t")}
    pruning = payload.get("pruning")
    return {"ready": True, "info": info, "series": series, "latest": payload["latest"], "radiative": payload["radiative"],
            "pruning": None if pruning is None else {"count": pruning["count"]}}


def load_snapshot(run, step):
    key = step
    if key in run.snapshot_cache:
        return run.snapshot_cache[key]
    path = os.path.join(run.folder, "psi", f"snapshot_{step:06d}.txt")
    dat = np.loadtxt(path, ndmin=2)
    Nr, n_modes = len(run.r), len(run.modes)
    if dat.shape[0] != Nr * n_modes:
        raise ValueError("Snapshot is still being written; try again shortly.")
    psi = (dat[:, 0] + 1j * dat[:, 1]).reshape(n_modes, Nr)
    if len(run.snapshot_cache) > 4:
        run.snapshot_cache.pop(next(iter(run.snapshot_cache)))
    run.snapshot_cache[key] = psi
    return psi


# Slice planes through the centre of mass: (horizontal, vertical) axes.
PLANES = {"xy": ("x", "y"), "zx": ("x", "z"), "zy": ("y", "z")}


def slice_geometry(run, r_plot, n_grid, plane="xy"):
    """Interpolation tables for one slice plane, shared by every snapshot.

    For each pixel: the radial index and weight into run.r, 1/r (0 outside the
    radial grid), cos(theta) and phi, so a snapshot costs one gather per mode.
    The angular factors are cached per mode on first use.
    """
    key = (float(r_plot), int(n_grid), len(run.r), plane)
    g = run.slice_geometry.get(key)
    if g is None:
        x = np.linspace(-r_plot, r_plot, n_grid)
        hh, vv = (a.ravel() for a in np.meshgrid(x, x, indexing="xy"))   # horizontal, vertical
        zero = np.zeros_like(hh)
        g = point_tables(run.r, *{"xy": (hh, vv, zero), "zx": (hh, zero, vv), "zy": (zero, hh, vv)}[plane])
        g["x"] = x
        if len(run.slice_geometry) > 4:
            run.slice_geometry.pop(next(iter(run.slice_geometry)))
        run.slice_geometry[key] = g
    return g


def point_tables(r, X, Y, Z):
    """Radial index/weight, 1/r (0 off the radial grid), cos(theta) and phi at points."""
    rr, phi = np.sqrt(X ** 2 + Y ** 2 + Z ** 2), np.arctan2(Y, X)
    cos_t = np.where(rr > 0, Z / np.maximum(rr, 1e-300), 1.0)
    inside = (rr >= r[0]) & (rr <= r[-1])
    idx = np.clip(np.searchsorted(r, rr) - 1, 0, len(r) - 2)
    w = np.clip((rr - r[idx]) / (r[idx + 1] - r[idx]), 0.0, 1.0)
    weight = np.where(inside & (rr > 0), 1.0 / np.maximum(rr, 1e-300), 0.0)
    return {"idx": idx, "w": w, "weight": weight, "phi": phi, "cos_t": cos_t, "eimphi": {}, "ytheta": {}}


def volume_geometry(run, r_plot, n):
    """Interpolation tables for a cube of side 2 r_plot, n points a side, z-major."""
    key = (float(r_plot), int(n), len(run.r))
    g = run.volume_geometry.get(key)
    if g is None:
        x = np.linspace(-r_plot, r_plot, n)
        Z, Y, X = (a.ravel() for a in np.meshgrid(x, x, x, indexing="ij"))
        g = point_tables(run.r, X, Y, Z)
        g["x"] = x
        if len(run.volume_geometry) > 1:
            run.volume_geometry.pop(next(iter(run.volume_geometry)))
        run.volume_geometry[key] = g
    return g


def active_modes(modes, mode_set, radiative):
    if mode_set == "radiative":
        return {tuple(m) for m in radiative}
    if mode_set == "bound":
        return set(modes) - {tuple(m) for m in radiative}
    return set(modes)


def field_density(psi, modes, active, g, equator=False):
    """|psi|^2 at the points of g: psi = sum U_LM(r)/r Y_LM(theta, phi), summed
    per m first so each exp(i m phi) is applied once. equator: theta = pi/2."""
    return np.abs(field_values(psi, modes, active, g, equator)) ** 2


def field_values(psi, modes, active, g, equator=False):
    """psi at the points of g (see field_density)."""
    idx, w = g["idx"], g["w"]
    by_m = {}
    for i, (l, m) in enumerate(modes):
        if (l, m) not in active:
            continue
        if equator:
            Y = Y_equator(l, m)
            if Y == 0.0:
                continue
        else:
            if (l, m) not in g["ytheta"]:
                g["ytheta"][(l, m)] = Y_theta(l, m, g["cos_t"]).astype(np.float32)
            Y = g["ytheta"][(l, m)]
        U = psi[i, idx] * (1 - w) + psi[i, idx + 1] * w
        by_m[m] = by_m.get(m, 0) + Y * U
    zz = np.zeros(idx.shape, dtype=complex)
    for m, part in by_m.items():
        if m not in g["eimphi"]:
            g["eimphi"][m] = np.exp(1j * m * g["phi"]).astype(np.complex64)
        zz += part * g["eimphi"][m]
    return zz * g["weight"]


# ----------------------------------------------------------------------------
# Modes about each black hole: the field re-expanded in spherical harmonics
# centred on the primary or the secondary.
# ----------------------------------------------------------------------------

def snapshot_orbit(run, step):
    """(t, R, theta, q) when snapshot `step` was written (diagnostic row snapshot_row)."""
    cfg = run.config
    with run.lock:
        rows = run.update()
        row = snapshot_row(cfg, step)
        if step >= 1 and 0 <= row < rows:
            if at_origin(cfg):
                return float(run.tables["t"].array()[row, 0]), 0.0, 0.0, 0.0
            return tuple(float(run.tables[k].array()[row, 0]) for k in ("t", "R_orb", "theta_orb", "q"))
    R, q = float(cfg["binary"]["R"]), float(cfg["binary"]["q"])
    if no_companion(cfg):  # the lone primary sits where the binary would have it
        return 0.0, lone_hole_x(cfg), 0.0, 0.0
    return 0.0, R, 0.0, q


def black_hole_position(center, R, theta, q, alone=False, primary=False):
    """Equatorial position of the primary (1) or the secondary (2) about the origin: the COM, or the
    primary itself with primary=True (binary.frame = "primary").
    Without a companion R_orb holds the primary's distance from the origin."""
    if alone and center == "primary":
        d, ang = R, theta
    elif alone:
        raise ValueError("This run has no companion")
    elif center == "primary":
        d, ang = (0.0 if primary else q / (1 + q) * R), theta
    elif center == "secondary":
        d, ang = (R if primary else R / (1 + q)), theta + math.pi
    else:
        raise ValueError(f"Unknown centre {center!r}")
    return np.array([d * math.cos(ang), d * math.sin(ang), 0.0])


def angular_grid(l_max):
    """Gauss-Legendre in cos(theta) on the upper hemisphere (the field is even
    in z: every mode has even l - m) and uniform phi, both about twice what an
    exact projection onto l <= l_max needs, which keeps the aliasing of higher
    multipoles below 1e-3 of each mode's mass."""
    nodes, weights = np.polynomial.legendre.leggauss(2 * l_max + 2)
    up = nodes > 0
    cos_t, w_t = nodes[up], 2.0 * weights[up]
    n_phi = 2 * l_max + 2
    phi = 2 * math.pi * np.arange(n_phi) / n_phi
    C, F = (a.ravel() for a in np.meshgrid(cos_t, phi, indexing="ij"))
    W = np.repeat(w_t, n_phi) * (2 * math.pi / n_phi)
    S = np.sqrt(1.0 - C ** 2)
    return np.stack([S * np.cos(F), S * np.sin(F), C], axis=1), C, F, W


def project_about(field, modes, center, rho_max, d_rho, chunk=48):
    """Masses sum_LM |U~_LM|^2 d rho of `field` re-expanded about `center`.

    field(X, Y, Z) gives psi at points; U~_LM(rho) = rho <Y_LM|psi(center + rho n)>.
    Returns (norm per mode, norm of the whole ball rho < rho_max)."""
    l_max = max(l for l, _ in modes)
    n_hat, C, F, W = angular_grid(l_max)
    Ystar = np.stack([np.conj(Y_theta(l, m, C) * np.exp(1j * m * F)) * W for l, m in modes], axis=1)
    rho = np.arange(1, int(rho_max / d_rho) + 1) * d_rho
    norms, ball = np.zeros(len(modes)), 0.0
    for a in range(0, len(rho), chunk):
        rr = rho[a:a + chunk]
        P = center[None, None, :] + rr[:, None, None] * n_hat[None, :, :]
        values = field(P[..., 0].ravel(), P[..., 1].ravel(), P[..., 2].ravel()).reshape(len(rr), len(W))
        U = rr[:, None] * (values @ Ystar)
        norms += (np.abs(U) ** 2).sum(axis=0) * d_rho
        ball += float(((np.abs(values) ** 2) @ W * rr ** 2).sum()) * d_rho
    return norms, ball


class ProjectionGeometry:
    """Re-expansion about a hole at distance d from the COM, cached per hole.

    The field is first rotated so the hole lies on the +z axis, where a
    translation along z keeps each m separate: the azimuthal integral is then
    exact and only a Gauss-Legendre integral over the polar angle about the
    hole is left, for every radius rho. The modes found there are rotated back
    to axes parallel to the COM frame. The rotations are computed numerically
    from Y_lm, so they follow the solver's convention, and the orbital phase
    only multiplies each COM mode by exp(i m phase): one geometry serves every
    snapshot of a fixed orbit."""

    def __init__(self, r, modes, d, rho_max, d_rho, beta_nodes=None):
        self.modes = modes
        self.L = L = max(l for l, _ in modes)
        self.full = [(l, m) for l in range(L + 1) for m in range(-l, l + 1)]
        self.d_rho = d_rho
        self.rho = np.arange(1, int(rho_max / d_rho) + 1) * d_rho
        nb = beta_nodes or 4 * (L + 1)
        cb, self.wb = np.polynomial.legendre.leggauss(nb)
        RR, CB = np.meshgrid(self.rho, cb, indexing="ij")          # (radius, polar node) about the hole
        rr = np.sqrt(RR ** 2 + d * d + 2 * RR * d * CB).ravel()
        cos_t = ((d + RR * CB).ravel() / np.maximum(rr, 1e-300))
        # Point-major float32 tables: gathering whole rows of the modes is
        # what makes a snapshot cheap.
        # what makes a snapshot cheap. The linear interpolation in r is folded
        # into the angular factors: psi_m(p) = sum (U[i] lo + U[i+1] hi).
        self.idx = np.clip(np.searchsorted(r, rr) - 1, 0, len(r) - 2)
        w = np.clip((rr - r[self.idx]) / (r[self.idx + 1] - r[self.idx]), 0.0, 1.0)[:, None]
        inv_r = np.where((rr > 0) & (rr <= r[-1]), 1.0 / np.maximum(rr, 1e-300), 0.0)
        Yt = (Y_theta_table(self.full, cos_t) * inv_r).T
        self.lo = np.ascontiguousarray(Yt * (1 - w), dtype=np.float32)
        self.hi = np.ascontiguousarray(Yt * w, dtype=np.float32)
        self.Yb = Y_theta_table(self.full, cb).astype(np.float64) * self.wb       # about the hole, weighted
        m_full = np.array([m for _, m in self.full])
        self.by_m = [np.where(m_full == m)[0] for m in range(-L, L + 1)]
        # Sums the modes of each m: (all modes) x (m = -L..L).
        self.sum_m = np.stack([(m_full == m).astype(np.complex64) for m in range(-L, L + 1)], axis=1)
        # Rotation taking e_z to e_x: A[l][m, m'] = <Y_lm | Y_lm'(Q n)>.
        self.A = rotation_blocks(L, np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))
        self.where = {lm: i for i, lm in enumerate(modes)}
        self.nbytes = self.lo.nbytes + self.hi.nbytes + self.idx.nbytes

    def project(self, psi, phase):
        """(norm per mode of `modes`, norm of the ball) about the hole for COM modes psi."""
        L, Nr = self.L, psi.shape[1]
        G, k = np.zeros((len(self.full), Nr), dtype=complex), 0
        for l in range(L + 1):
            Ul = np.zeros((2 * l + 1, Nr), dtype=complex)
            for m in range(-l, l + 1):
                if (l, m) in self.where:
                    Ul[m + l] = psi[self.where[(l, m)]] * np.exp(1j * m * phase)
            G[k:k + 2 * l + 1] = self.A[l] @ Ul
            k += 2 * l + 1
        GT = np.ascontiguousarray(G.T, dtype=np.complex64)
        # The exp(i m phi) part of psi at every point, one column per m, in
        # blocks of points that stay in cache.
        Hm = np.empty((len(self.idx), self.sum_m.shape[1]), dtype=np.complex64)
        for a in range(0, len(self.idx), 512):
            i = self.idx[a:a + 512]
            Hm[a:a + 512] = (GT[i] * self.lo[a:a + 512] + GT[i + 1] * self.hi[a:a + 512]) @ self.sum_m
        Hm = Hm.astype(complex)
        n_rho, nb = len(self.rho), len(self.wb)
        Gt, ball = np.zeros((len(self.full), n_rho), dtype=complex), 0.0
        for j, sel in enumerate(self.by_m):
            H = Hm[:, j].reshape(n_rho, nb)
            Gt[sel] = 2 * math.pi * self.rho[None, :] * (self.Yb[sel] @ H.T)
            ball += 2 * math.pi * float(((np.abs(H) ** 2) @ self.wb * self.rho ** 2).sum()) * self.d_rho
        norms_full, k = np.zeros(len(self.full)), 0
        for l in range(L + 1):
            # Back to axes parallel to the COM frame; the phase drops out of |.|^2.
            Hl = self.A[l].conj().T @ Gt[k:k + 2 * l + 1]
            norms_full[k:k + 2 * l + 1] = (np.abs(Hl) ** 2).sum(axis=1) * self.d_rho
            k += 2 * l + 1
        index = {lm: i for i, lm in enumerate(self.full)}
        return np.array([norms_full[index[lm]] for lm in self.modes]), ball


def rotation_blocks(L, Q):
    """A[l][m, m'] = integral of conj(Y_lm(n)) Y_lm'(Q n) over the sphere, by quadrature."""
    n = 2 * L + 4
    c, wc = np.polynomial.legendre.leggauss(n)
    phi = 2 * math.pi * np.arange(2 * n) / (2 * n)
    C, F = (a.ravel() for a in np.meshgrid(c, phi, indexing="ij"))
    W = np.repeat(wc, 2 * n) * (math.pi / n)
    S = np.sqrt(1.0 - C ** 2)
    QN = np.stack([S * np.cos(F), S * np.sin(F), C], axis=1) @ Q.T
    cq, fq = np.clip(QN[:, 2], -1.0, 1.0), np.arctan2(QN[:, 1], QN[:, 0])
    blocks = []
    for l in range(L + 1):
        ms = range(-l, l + 1)
        Y = np.stack([Y_theta(l, m, C) * np.exp(1j * m * F) for m in ms])
        YQ = np.stack([Y_theta(l, m, cq) * np.exp(1j * m * fq) for m in ms])
        blocks.append((np.conj(Y) * W) @ YQ.T)
    return blocks


def projection_geometry(run, center, d, rho_max):
    """The cached geometry for a hole at distance d (kept for the two holes)."""
    key = (center, round(d, 9), round(rho_max, 9))
    g = run.projection_geometry.get(key)
    if g is None:
        g = ProjectionGeometry(run.r, run.modes, d, rho_max, float(run.r[1] - run.r[0]))
        stale = [k for k in run.projection_geometry if k[0] == center]
        for k in stale:     # an evolving orbit: keep only the latest per hole
            del run.projection_geometry[k]
        run.projection_geometry[key] = g
    return g


def snapshot_field(run, psi):
    """psi(X, Y, Z) of a snapshot, from its modes about the COM."""
    every = set(run.modes)
    return lambda X, Y, Z: field_values(psi, run.modes, every, point_tables(run.r, X, Y, Z))


def centred_modes(run, step, center):
    """Mass per mode about one black hole at snapshot `step`, cached per run."""
    key = (step, center)
    hit = run.projection_cache.get(key)
    if hit is not None:
        return hit
    t, R, theta, q = snapshot_orbit(run, step)
    pos = black_hole_position(center, R, theta, q, no_companion(run.config), primary_frame(run.config))
    d, phase = float(np.hypot(pos[0], pos[1])), math.atan2(pos[1], pos[0])
    # The ball about the hole inside the extraction sphere, where M_c is measured.
    r_ex = min(float(run.config.get("simulation", {}).get("r_ex", 1000.0)), float(run.r[-1]))
    mu = run.config["atom"]["mu"]
    norms, ball = projection_geometry(run, center, d, r_ex - d).project(load_snapshot(run, step), phase)
    out = {"t": t, "R": R, "masses": norms * mu, "ball": ball * mu}
    run.projection_cache[key] = out
    return out


def projection_payload(run, center, budget=3.0):
    """Mass per mode about one black hole at every snapshot. Snapshots not yet
    projected within `budget` seconds are left for the next request."""
    if center not in ("primary", "secondary"):
        raise ValueError(f"Unknown centre {center!r}")
    if center == "secondary" and no_companion(run.config):
        raise ValueError("This run has no companion")
    steps = run.snapshot_steps()
    start, done = time.time(), []
    for step in steps:
        if (step, center) not in run.projection_cache and time.time() - start > budget:
            break
        try:
            done.append((step, centred_modes(run, step, center)))
        except ValueError:    # snapshot still being written
            break
    masses = np.array([p["masses"] for _, p in done]).reshape(len(done), len(run.modes))
    ball = np.array([p["ball"] for _, p in done])
    return {
        "center": center, "steps": [s for s, _ in done], "t": [p["t"] for _, p in done],
        "R": [p["R"] for _, p in done], "ball": clean(ball),
        "masses": [clean(masses[:, i]) for i in range(len(run.modes))],
        # The ball's mass outside the modes evolved about the COM (l > l_max).
        "higher": clean(np.maximum(ball - masses.sum(axis=1), 0.0)),
        "remaining": len(steps) - len(done),
    }


def volume_payload(run, step, r_plot, n, mode_set, radiative):
    key = (step, float(r_plot), int(n), mode_set, json.dumps(sorted(map(list, radiative))))
    hit = run.volume_cache.get(key)
    if hit is not None:
        run.volume_cache.move_to_end(key)
        return hit
    psi = load_snapshot(run, step)
    g = volume_geometry(run, r_plot, n)
    density = field_density(psi, run.modes, active_modes(run.modes, mode_set, radiative), g)
    out = {"step": step, "n": int(n), "extent": float(r_plot), "density_f32": f32_b64(density)}
    run.volume_cache[key] = out
    while len(run.volume_cache) > 8:
        run.volume_cache.popitem(last=False)
    return out


def f32_b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def snapshot_payload(run, step, r_plot, n_grid, mode_set, radiative, plane="xy"):
    key = (step, float(r_plot), int(n_grid), mode_set, json.dumps(sorted(map(list, radiative))), plane)
    hit = run.payload_cache.get(key)
    if hit is not None:
        run.payload_cache.move_to_end(key)
        return hit
    out = _snapshot_payload(run, step, r_plot, n_grid, mode_set, radiative, plane)
    run.payload_cache[key] = out
    while len(run.payload_cache) > 48:
        run.payload_cache.popitem(last=False)
    return out


def _snapshot_payload(run, step, r_plot, n_grid, mode_set, radiative, plane="xy"):
    cfg = run.config
    mu = cfg["atom"]["mu"]
    psi = load_snapshot(run, step)
    r, modes = run.r, run.modes

    # Snapshot n is written by step n, i.e. diagnostic row n // diagnostics_every - 1.
    with run.lock:
        rows = run.update()
        row = snapshot_row(cfg, step)
        if step >= 1 and 0 <= row < rows:
            t_s = float(run.tables["t"].array()[row, 0])
            R_s = float(run.tables["R_orb"].array()[row, 0])
            th_s = float(run.tables["theta_orb"].array()[row, 0])
            q_s = float(run.tables["q"].array()[row, 0])
            if at_origin(cfg):
                R_s, th_s, q_s = 0.0, 0.0, 0.0
            norms0 = run.tables["norms"].array()[0]
        else:
            t_s, R_s, th_s, q_s = 0.0, cfg["binary"]["R"], 0.0, cfg["binary"]["q"]
            if no_companion(cfg):  # the lone primary sits where the binary would have it
                R_s, q_s = lone_hole_x(cfg), 0.0
            norms0 = run.tables["norms"].array()[0] if run.tables["norms"].rows else None

    ir = pick(len(r), 2500)
    radial = np.abs(psi[:, ir]) ** 2

    n0, l0 = cfg["atom"].get("n", 2), cfg["atom"].get("l", 1)
    ref = None
    if norms0 is not None:
        U0 = hydrogenic_U(n0, l0, r[ir], mu, mu)
        ref = clean(np.abs(U0) ** 2 * float(np.sum(norms0)), 5)

    # Slice through the COM: psi = sum U_LM(r)/r Y_LM(theta, phi), summed per m
    # first so each exp(i m phi) is applied once. In the xy plane theta = pi/2.
    if plane not in PLANES:
        raise ValueError(f"Unknown plane {plane!r}")
    g = slice_geometry(run, r_plot, n_grid, plane)
    x = g["x"]
    density = field_density(psi, modes, active_modes(modes, mode_set, radiative), g, plane == "xy").reshape(len(x), len(x))

    return {
        "step": step, "t": t_s, "R": R_s, "theta": th_s, "q": q_s, "alone": no_companion(cfg),
        "primary": primary_frame(cfg),
        "r": clean(r[ir], 8), "radial_f32": f32_b64(radial), "reference": ref,
        "reference_label": f"initial |U_{n0}{l0}|² (pure state)",
        # Row-major float32, base64: a quarter of the JSON size and no parsing.
        "x": clean(x, 6), "n": len(x), "plane": plane, "density_f32": f32_b64(density),
    }


# ----------------------------------------------------------------------------
# Server
# ----------------------------------------------------------------------------

def is_run(path):
    return os.path.isfile(os.path.join(path, "config.toml")) and os.path.isfile(os.path.join(path, "t.txt"))


# Folders that belong to a run, or are never worth descending into.
SKIP_DIRS = {"psi", "__pycache__", "node_modules", "env", "venv"}
_RUNS_CACHE = {"key": None, "time": 0.0, "runs": []}
_RUNS_LOCK = threading.Lock()


def list_runs(root, depth=4, ttl=10.0):
    """Run folders at or below root, newest first.

    Descends up to `depth` levels (so root/task/Simulation_* is found), does not
    look inside a run folder, and skips hidden folders. The walk is cached for
    `ttl` seconds because every request validates its run against this list
    and a shared cluster filesystem makes directory listings slow.
    """
    key = (root, depth)
    with _RUNS_LOCK:
        if _RUNS_CACHE["key"] == key and time.monotonic() - _RUNS_CACHE["time"] < ttl:
            return _RUNS_CACHE["runs"]
    if is_run(root):
        out = [root]
    else:
        out, seen = [], set()
        base = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _ in os.walk(root, followlinks=True):
            if is_run(dirpath):
                real = os.path.realpath(dirpath)       # a run linked twice is listed once
                if real not in seen:
                    seen.add(real); out.append(os.path.abspath(dirpath))
                dirnames[:] = []
                continue
            if dirpath.count(os.sep) - base >= depth:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
        out = sorted(out, key=lambda p: os.path.getmtime(os.path.join(p, "t.txt")), reverse=True)
    with _RUNS_LOCK:
        _RUNS_CACHE.update(key=key, time=time.monotonic(), runs=out)
    return out


def run_label(root, folder):
    """(group, name) for the run picker: the run's parent relative to root, and its folder name."""
    rel = os.path.relpath(folder, root)
    group = os.path.dirname(rel)
    return ("" if group in ("", ".") else group), os.path.basename(folder)


_BRIEF_CACHE = {}


def run_brief(folder):
    """Key parameters from config.toml for the run picker, cached on the file's mtime."""
    path = os.path.join(folder, "config.toml")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {}
    hit = _BRIEF_CACHE.get(folder)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        cfg = {}
    get = lambda sec, key, default: (cfg.get(sec, {}) or {}).get(key, default)
    try:
        brief = {"q": float(get("binary", "q", 0.001)), "mu": float(get("atom", "mu", 0.2)),
                 "M_c": float(get("atom", "M_c", 0.0)), "R0": float(get("binary", "R", 50.0)),
                 "counter": bool(get("binary", "counter", False)),
                 "evolving": bool(get("simulation", "evolve_orbit", False)),
                 "absorption": bool(get("simulation", "absorption", False)),
                 "alone": no_companion(cfg)}
    except (TypeError, ValueError):
        brief = {}
    _BRIEF_CACHE[folder] = (mtime, brief)
    return brief


# Left out of the diagnostics download: the restart state is large and not a diagnostic.
DOWNLOAD_SKIP = {"checkpoint.bin"}


def add_run_to_zip(zf, folder, step, prefix):
    """Add the run's top-level files (minus DOWNLOAD_SKIP) and one psi snapshot under `prefix`/.

    `step` picks psi/snapshot_<step>.txt; None takes the latest snapshot. Other
    subfolders (psi_dt, the rest of psi) are left out. Returns the step added.
    """
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        if entry.is_file() and entry.name not in DOWNLOAD_SKIP and not entry.name.startswith("."):
            zf.write(entry.path, f"{prefix}/{entry.name}")
    if step is None:
        steps = get_run(folder).snapshot_steps()
        step = steps[-1] if steps else None
    if step is not None:
        snap = os.path.join(folder, "psi", f"snapshot_{step:06d}.txt")
        if os.path.isfile(snap):
            zf.write(snap, f"{prefix}/psi/snapshot_{step:06d}.txt")
            return step
    return None


def disk_usage(folder):
    """Bytes the run folder takes: snapshots (psi/), psi_dt/, diagnostics and the rest."""
    out = {"total": 0, "snapshots": 0, "snapshot_count": 0, "psi_dt": 0, "diagnostics": 0, "checkpoint": 0, "other": 0}
    for root, dirs, files in os.walk(folder):
        sub = os.path.relpath(root, folder).split(os.sep)[0]
        for name in files:
            try:
                size = os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
            out["total"] += size
            if sub == "psi":
                out["snapshots"] += size
                out["snapshot_count"] += bool(SNAPSHOT_RE.match(name))
            elif sub == "psi_dt":
                out["psi_dt"] += size
            elif sub == "." and name == "checkpoint.bin":
                out["checkpoint"] += size
            elif sub == "." and name.endswith(".txt"):
                out["diagnostics"] += size
            else:
                out["other"] += size
    steps = get_run(folder).snapshot_steps()
    out["steps"] = steps
    out["sizes"] = {}
    for step in steps:
        try:
            out["sizes"][step] = os.stat(os.path.join(folder, "psi", f"snapshot_{step:06d}.txt")).st_size
        except OSError:
            pass
    return out


def snapshot_plan(steps, mode, every=None, keep=None):
    """Snapshot steps to delete. The latest snapshot is always kept: it is the one a
    resumed run restarts from (with checkpoint.bin), and older ones would make the
    resume drop every diagnostic row after them.
    mode "thin": keep every `every`-th snapshot (counting from the first) and the latest.
    mode "keep": keep only the steps in `keep` and the latest."""
    if not steps:
        return []
    if mode == "thin":
        every = int(every)
        if every < 2:
            raise ValueError("thin needs every >= 2")
        kept = {s for i, s in enumerate(steps) if i % every == 0}
    elif mode == "keep":
        kept = {int(k) for k in (keep or [])}
    else:
        raise ValueError(f"unknown mode {mode!r}")
    kept.add(steps[-1])
    return [s for s in steps if s not in kept]


def delete_snapshots(run, delete):
    """Remove psi/ (and psi_dt/) snapshots of the given steps. Returns (files, bytes) removed."""
    files = freed = 0
    present = set(run.snapshot_steps())
    for step in delete:
        if step not in present or step == max(present):
            continue
        for sub in ("psi", "psi_dt"):
            path = os.path.join(run.folder, sub, f"snapshot_{int(step):06d}.txt")
            try:
                size = os.stat(path).st_size
                os.remove(path)
            except FileNotFoundError:
                continue
            files += 1
            freed += size
    with run.lock:
        run.snapshot_cache.clear()
        run.payload_cache.clear()
        run.volume_cache.clear()
        run.projection_cache.clear()
    return files, freed


# Files with one row per diagnostic step (the solver's write_quantity_line outputs).
# Thinning keeps every m-th row of each; anything else in the folder is left alone.
ROW_FILES = SCALAR_FILES + MODE_FILES + [
    "mass_budget", "Lz_budget", "Lz_absorbed_rate", "spins", "cap_modes", "horizon_power",
    "self_gravity", "levels", "auger_probe", "absorbed_channels", "momentum"]
LIVE_SECONDS = 120  # a run whose t.txt changed this recently is taken to be running


def count_lines(path):
    """Complete (newline-terminated) lines in a file."""
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            n += chunk.count(b"\n")
    return n


def diagnostics_factors(cfg):
    """Thinning factors m >= 2 that keep a row at every snapshot: save_every % (k m) == 0."""
    k = diag_every(cfg)
    per = int(cfg.get("simulation", {}).get("save_every", 50)) // k
    return [m for m in range(2, per + 1) if per % m == 0]


def diagnostics_plan(run, factor=None):
    """What thinning the diagnostics by `factor` would do: files, rows kept, bytes saved.
    Without a factor, only the current state (stride, rows, allowed factors, size)."""
    cfg = run.config
    k = diag_every(cfg)
    files = []
    for name in ROW_FILES:
        path = os.path.join(run.folder, name + ".txt")
        try:
            size = os.stat(path).st_size
        except OSError:
            continue
        if size:
            files.append({"name": name + ".txt", "bytes": size, "rows": count_lines(path)})
    # Every file starts at step 1 (the solver pads files switched on later), but optional
    # ones can stop early (switched off on a resume): the core tables set the row count.
    core = {n + ".txt" for n in SCALAR_FILES + MODE_FILES}
    rows = min((f["rows"] for f in files if f["name"] in core), default=0)
    out = {"diagnostics_every": k, "rows": rows, "steps": rows * k,
           "factors": diagnostics_factors(cfg), "bytes": sum(f["bytes"] for f in files),
           "files": files, "live": time.time() - run.last_modified() < LIVE_SECONDS}
    if factor is not None:
        m = int(factor)
        if m not in out["factors"]:
            raise ValueError(f"factor {m} is not allowed: save_every / diagnostics_every = "
                             f"{int(cfg['simulation'].get('save_every', 50)) // k} must be a multiple of it")
        kept = rows // m
        out.update(factor=m, new_every=k * m, kept_rows=kept,
                   saved=sum(f["bytes"] - f["bytes"] * (min(f["rows"], rows) // m) // f["rows"]
                             for f in files if f["rows"]))
    return out


def set_config_value(text, section, key, value):
    """config.toml text with `key = value` set in [section] (added if missing)."""
    lines = text.splitlines(keepends=True)
    head = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]\s*(#.*)?$")
    start = end = None
    for i, line in enumerate(lines):
        m = head.match(line)
        if m:
            if start is not None:
                end = i
                break
            if m.group(1) == section:
                start = i
    if start is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        return "".join(lines) + f"\n[{section}]\n{key} = {value}\n"
    end = len(lines) if end is None else end
    keyre = re.compile(rf"^(\s*){re.escape(key)}\s*=")
    for i in range(start + 1, end):
        if keyre.match(lines[i]):
            lines[i] = f"{keyre.match(lines[i]).group(1)}{key} = {value}\n"
            return "".join(lines)
    lines.insert(start + 1, f"{key} = {value}\n")
    return "".join(lines)


def thin_diagnostics(run, factor):
    """Keep one diagnostic row in every `factor`: the rows of steps that are multiples of
    diagnostics_every * factor, so every snapshot keeps its row and a resume still works.
    Rows past the shortest core table (a step cut short) are dropped. Records the new stride in
    the run's config.toml. Refuses a run that is still writing."""
    plan = diagnostics_plan(run, factor)
    if plan["live"]:
        raise RuntimeError("the run is still writing (t.txt changed less than "
                           f"{LIVE_SECONDS} s ago): stop it before thinning its diagnostics")
    m, rows = plan["factor"], plan["rows"]
    stamps, temps = {}, []
    try:
        for f in plan["files"]:
            path = os.path.join(run.folder, f["name"])
            st = os.stat(path)
            stamps[path] = (st.st_atime, st.st_mtime)
            fd, tmp = tempfile.mkstemp(prefix="." + f["name"] + ".", dir=run.folder)
            temps.append((tmp, path))
            with open(path, "rb") as src, os.fdopen(fd, "wb") as dst:
                for i, line in enumerate(src):
                    if i >= rows or not line.endswith(b"\n"):
                        break
                    if (i + 1) % m == 0:
                        dst.write(line)
            os.chmod(tmp, st.st_mode & 0o777)
    except BaseException:
        for tmp, _ in temps:
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    for tmp, path in temps:
        os.replace(tmp, path)
        os.utime(path, stamps[path])  # keep the run's age: thinning is not new output
    cfg_path = os.path.join(run.folder, "config.toml")
    with open(cfg_path, encoding="utf-8") as f:
        text = f.read()
    st = os.stat(cfg_path)
    text = set_config_value(text, "simulation", "diagnostics_every", plan["new_every"])
    tomllib.loads(text)  # never leave a config the solver cannot read
    with open(cfg_path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(cfg_path + ".tmp", cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime))
    with RUNS_LOCK:  # reload: config, tables and caches all change
        RUNS.pop(os.path.realpath(run.folder), None)
    return plan


def run_tag(folder):
    """Folder name for a run in a multi-run zip, e.g. q0.01_R40_Mc0.01_counter."""
    b = run_brief(folder)
    if not b:
        return os.path.basename(os.path.normpath(folder))
    return f"q{b['q']:g}_R{b['R0']:g}_Mc{b['M_c']:g}_{'counter' if b['counter'] else 'co'}"


def write_runs_zip(items, out):
    """Zip several runs, each (folder, step, label path), into subfolders named by run_tag.

    Runs sharing the same parameters get _2, _3, ... appended. An index.txt maps
    each subfolder back to its run folder and the snapshot included.
    """
    used, index = {}, ["# subfolder\tsnapshot step\trun folder"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for folder, step, shown in items:
            tag = run_tag(folder)
            used[tag] = used.get(tag, 0) + 1
            if used[tag] > 1:
                tag = f"{tag}_{used[tag]}"
            added = add_run_to_zip(zf, folder, step, tag)
            index.append(f"{tag}\t{'-' if added is None else added}\t{shown}")
        zf.writestr("index.txt", "\n".join(index) + "\n")


class Handler(BaseHTTPRequestHandler):
    root = "."
    root_real = "."
    max_points = 4000
    depth = 4

    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def run_from(self, qs):
        folder = qs.get("run", [None])[0]
        if folder is None:
            runs = list_runs(self.root, self.depth)
            if not runs:
                raise ValueError("No simulation folders found")
            folder = runs[0]
        # Any run folder inside the watched tree (checked directly, so a new run
        # works before the cached listing refreshes) or reached through a
        # symlink in it (then it is in the listing).
        real = os.path.realpath(folder)
        inside = real == self.root_real or real.startswith(self.root_real.rstrip(os.sep) + os.sep)
        if not (is_run(real) and (inside or os.path.abspath(folder) in list_runs(self.root, self.depth))):
            raise ValueError("Unknown run folder")
        return get_run(real)

    def send_zip(self, build, fname):
        # Spool to a temp file so large runs are not held in memory.
        with tempfile.TemporaryFile() as tmp:
            build(tmp)
            size = tmp.tell(); tmp.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            while chunk := tmp.read(1 << 20):
                self.wfile.write(chunk)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if url.path == "/api/download":
                # {"runs": [{"run": folder, "step": n or null (latest snapshot)}, ...]}
                items = []
                for it in body.get("runs", []):
                    run = self.run_from({"run": [it["run"]]})
                    step = it.get("step")
                    items.append((run.folder, None if step is None else int(step), os.path.abspath(it["run"])))
                if not items:
                    raise ValueError("No runs selected")
                self.send_zip(lambda out: write_runs_zip(items, out), f"simulations_{len(items)}runs.zip")
            elif url.path == "/api/snapshots/prune":
                # {"run": folder, "mode": "thin" | "keep", "every": k, "keep": [steps], "dry_run": bool}
                run = self.run_from({"run": [body.get("run")]})
                steps = run.snapshot_steps()
                delete = snapshot_plan(steps, body.get("mode"), body.get("every"), body.get("keep"))
                usage = disk_usage(run.folder)
                plan = {"delete": delete, "keep": [s for s in steps if s not in set(delete)],
                        "bytes": sum(usage["sizes"].get(s, 0) for s in delete)}
                if not body.get("dry_run", True):
                    files, freed = delete_snapshots(run, delete)
                    plan.update(deleted_files=files, freed=freed, usage=disk_usage(run.folder))
                self.send(200, json.dumps(plan))
            elif url.path == "/api/diagnostics/thin":
                # {"run": folder, "factor": m, "dry_run": bool}
                run = self.run_from({"run": [body.get("run")]})
                if body.get("dry_run", True):
                    plan = diagnostics_plan(run, body.get("factor"))
                else:
                    plan = thin_diagnostics(run, body.get("factor"))
                    plan["usage"] = disk_usage(run.folder)
                    plan["done"] = True
                self.send(200, json.dumps(plan))
            else:
                self.send(404, json.dumps({"error": "not found"}))
        except Exception as exc:
            self.send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}))

    def do_GET(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        try:
            if url.path == "/":
                with open(os.path.join(SCRIPT_DIR, "live_dashboard.html"), "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif url.path.startswith("/assets/"):
                name = os.path.basename(url.path)
                path = os.path.join(SCRIPT_DIR, "assets", name)
                types = {".woff2": "font/woff2", ".ttf": "font/ttf", ".svg": "image/svg+xml", ".css": "text/css", ".js": "application/javascript"}
                if not name or not os.path.isfile(path):
                    self.send(404, "not found", "text/plain")
                else:
                    with open(path, "rb") as f:
                        self.send(200, f.read(), types.get(os.path.splitext(name)[1], "application/octet-stream"))
            elif url.path == "/favicon.ico":
                self.send(204, b"", "image/x-icon")
            elif url.path == "/api/runs":
                # ?rescan=1 walks the folder again instead of using the cached listing.
                runs = list_runs(self.root, self.depth, ttl=0.0 if qs.get("rescan", ["0"])[0] == "1" else 10.0)
                self.send(200, json.dumps([dict(zip(("group", "name"), run_label(self.root_real, p)), folder=p,
                                                params=run_brief(p)) for p in runs]))
            elif url.path == "/api/data":
                run = self.run_from(qs)
                window = float(qs.get("window", ["0"])[0] or 0)
                payload = data_payload(run, window, self.max_points)
                if qs.get("scalars", ["0"])[0] == "1":
                    payload = scalar_payload(payload)
                self.send(200, json.dumps(payload))
            elif url.path == "/api/snapshot":
                run = self.run_from(qs)
                step = int(qs["step"][0])
                r_plot = float(qs.get("rplot", ["200"])[0])
                n_grid = max(64, min(600, int(qs.get("grid", ["300"])[0])))
                mode_set = qs.get("set", ["all"])[0]
                plane = qs.get("plane", ["xy"])[0]
                radiative = json.loads(qs.get("radiative", ["[]"])[0])
                self.send(200, json.dumps(snapshot_payload(run, step, r_plot, n_grid, mode_set, radiative, plane)))
            elif url.path == "/api/volume":
                run = self.run_from(qs)
                step = int(qs["step"][0])
                r_plot = float(qs.get("rplot", ["200"])[0])
                n = max(24, min(128, int(qs.get("n", ["64"])[0])))
                radiative = json.loads(qs.get("radiative", ["[]"])[0])
                self.send(200, json.dumps(volume_payload(run, step, r_plot, n, qs.get("set", ["all"])[0], radiative)))
            elif url.path == "/api/disk":
                run = self.run_from(qs)
                usage = disk_usage(run.folder)
                usage["diag"] = diagnostics_plan(run)
                self.send(200, json.dumps(usage))
            elif url.path == "/api/projection":
                run = self.run_from(qs)
                self.send(200, json.dumps(projection_payload(run, qs.get("center", ["primary"])[0])))
            elif url.path == "/api/download":
                run = self.run_from(qs)
                step = qs.get("step", [""])[0]
                step = int(step) if step.strip() else None
                name = os.path.basename(os.path.normpath(run.folder))
                fname = name + (f"_step{step:06d}" if step is not None else "") + ".zip"

                def build(out):
                    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                        add_run_to_zip(zf, run.folder, step, name)
                self.send_zip(build, fname)
            else:
                self.send(404, json.dumps({"error": "not found"}))
        except Exception as exc:  # report to the page instead of dropping the request
            self.send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=os.path.join(SCRIPT_DIR, "..", "runs"),
                        help="a folder containing Simulation_* runs, possibly in task subfolders, "
                             "or one run folder (default: ../runs)")
    parser.add_argument("--depth", type=int, default=4,
                        help="how many folder levels below PATH to search for runs (default: 4)")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--max-points", type=int, default=4000,
                        help="time samples sent per curve (the run is decimated evenly)")
    args = parser.parse_args()

    Handler.root = os.path.realpath(args.path)
    Handler.root_real = Handler.root
    Handler.depth = max(1, args.depth)
    Handler.max_points = args.max_points
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Watching {Handler.root}")
    print(f"Dashboard at http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
