import runge_kutta_multi_1 as rkm
import matplotlib
matplotlib.rc('font', family='Century')
import matplotlib.pyplot as plt
import Inverse_fourier_1 as invf
import numpy as np
import scipy.interpolate as spi
import phi_stochastic_1 as pstoch
import time
from matplotlib.animation import FuncAnimation
from propagation_with_potential_phi_1 import solve_potential_from_material_derivative
from sklearn.cluster import DBSCAN


ITERS = 1000
DT = 1
ONLY_EPS = False
METHOD = "linear"
DISTRIBUTE = "linspace"

Nx = 100
Ny = 100

t0 = 0.0
SEED = np.random.randint(0, 100)

SCALE_FACTOR = 1
GAMMA = 0.5

CLUSTER_THRESHOLD = 2.0
EPS = 50
MIN_SAMPLES = 30

TRACKING_MAX_DIST = 40
MIN_TRACK_LENGTH = 50

SAVE_GIF = False
ANIMATION_SECONDS = 0
TOTAL_FRAMES = 1


def periodic_distance(p1, p2, Lx, Ly):
    dx = abs(p1[0] - p2[0])
    dy = abs(p1[1] - p2[1])

    dx = min(dx, Lx - dx)
    dy = min(dy, Ly - dy)

    return np.sqrt(dx**2 + dy**2)


def periodic_center_of_mass(x, y, weights, xmin, xmax, ymin, ymax):
    Lx = xmax - xmin
    Ly = ymax - ymin

    theta_x = 2 * np.pi * (x - xmin) / Lx
    theta_y = 2 * np.pi * (y - ymin) / Ly

    sin_x = np.sum(weights * np.sin(theta_x)) / np.sum(weights)
    cos_x = np.sum(weights * np.cos(theta_x)) / np.sum(weights)

    sin_y = np.sum(weights * np.sin(theta_y)) / np.sum(weights)
    cos_y = np.sum(weights * np.cos(theta_y)) / np.sum(weights)

    theta_x_cm = np.arctan2(sin_x, cos_x)
    theta_y_cm = np.arctan2(sin_y, cos_y)

    if theta_x_cm < 0:
        theta_x_cm += 2 * np.pi
    if theta_y_cm < 0:
        theta_y_cm += 2 * np.pi

    x_cm = xmin + Lx * theta_x_cm / (2 * np.pi)
    y_cm = ymin + Ly * theta_y_cm / (2 * np.pi)

    return x_cm, y_cm


def periodic_dbscan_3x3(points, xmin, xmax, ymin, ymax, eps, min_samples):
    if len(points) == 0:
        return np.array([], dtype=int)

    Lx = xmax - xmin
    Ly = ymax - ymin

    copies = []

    for sx in [-Lx, 0, Lx]:
        for sy in [-Ly, 0, Ly]:
            copies.append(points + np.array([sx, sy]))

    all_points = np.vstack(copies)

    db = DBSCAN(eps=eps, min_samples=min_samples)
    all_labels = db.fit_predict(all_points)

    N = len(points)
    center_labels = all_labels[4 * N:5 * N].copy()

    return center_labels


def extract_clusters_at_frame(
    n,
    x_hist,
    y_hist,
    C_hist,
    time_hist,
    xmin,
    xmax,
    ymin,
    ymax,
    lx_box,
    ly_box,
    threshold,
    eps,
    min_samples
):
    C_now = C_hist[n]

    x_now = ((x_hist[n] - xmin) % lx_box) + xmin
    y_now = ((y_hist[n] - ymin) % ly_box) + ymin

    mask = C_now > threshold

    if not np.any(mask):
        return []

    points = np.column_stack((x_now[mask], y_now[mask]))
    weights = C_now[mask]

    labels = periodic_dbscan_3x3(
        points,
        xmin,
        xmax,
        ymin,
        ymax,
        eps=eps,
        min_samples=min_samples
    )

    clusters = []

    for lab in sorted(set(labels)):
        if lab == -1:
            continue

        group = labels == lab

        x_group = points[group, 0]
        y_group = points[group, 1]
        C_group = weights[group]

        mass = np.sum(C_group)

        x_cm, y_cm = periodic_center_of_mass(
            x_group,
            y_group,
            C_group,
            xmin,
            xmax,
            ymin,
            ymax
        )

        clusters.append({
            "time_index": n,
            "time": time_hist[n],
            "label": lab,
            "x_cm": x_cm,
            "y_cm": y_cm,
            "mass": mass,
            "n_particles": np.sum(group),
            "mean_C": np.mean(C_group),
            "max_C": np.max(C_group)
        })

    return clusters


def track_cluster_centres(
    cluster_centres_by_frame,
    cluster_masses_by_frame,
    time_hist,
    Lx,
    Ly,
    max_dist
):
    tracks = []
    active_tracks = []

    for n in range(len(time_hist)):

        centres = cluster_centres_by_frame[n]
        masses = cluster_masses_by_frame[n]

        assigned = set()
        new_active = []

        for track_id in active_tracks:

            last_centre = tracks[track_id][-1]["centre"]

            best_j = None
            best_dist = np.inf

            for j in range(len(centres)):
                if j in assigned:
                    continue

                dist = periodic_distance(
                    last_centre,
                    centres[j],
                    Lx,
                    Ly
                )

                if dist < best_dist:
                    best_dist = dist
                    best_j = j

            if best_j is not None and best_dist <= max_dist:
                tracks[track_id].append({
                    "time": time_hist[n],
                    "centre": centres[best_j],
                    "mass": masses[best_j]
                })
                assigned.add(best_j)
                new_active.append(track_id)

        for j in range(len(centres)):
            if j not in assigned:
                tracks.append([{
                    "time": time_hist[n],
                    "centre": centres[j],
                    "mass": masses[j]
                }])
                new_active.append(len(tracks) - 1)

        active_tracks = new_active

    return tracks

# Build velocity fields

start = time.time()

u_arr, v_arr = None, None
old_psi = None

phis = pstoch.vector_solve_stochastic_phi(
    days=int(ITERS * DT),
    size=(200, 200),
    dt=DT,
    strength=0.01
)

print("PHI time:", time.time() - start)

start = time.time()

for j in range(ITERS + 1):

    if j == 0:
        rX, rY, rx, ry, romega, rA_base, rdx, rdy, rq, rK, rL = invf.init_rossby()

    phi_now = phis[j]

    X, Y, exes, whys, psi_real, u, v, q, A_mag, A, omega, phi, dX, dY, kay, ell = invf.generate_rossby_field_2(
        rX, rY, rx, ry, rq, romega, rA_base, rdx, rdy, rK, rL,
        t=j * DT,
        given_phi=phi_now.astype(np.float64)
    )

    if j == 0:
        print("max speed =", np.max(np.sqrt(u**2 + v**2)))

    if j % 100 == 0:
        print("velocity step:", j)

    if old_psi is None:
        old_psi = psi_real

    if GAMMA != 0:
        pot = solve_potential_from_material_derivative(
            psi_real,
            old_psi,
            dt=DT,
            dx=dX,
            dy=dY,
            K=kay,
            L=ell,
            Rd=100
        )

        u_p = np.gradient(pot, dX, axis=1)
        v_p = np.gradient(pot, dY, axis=0)

        u = GAMMA * u_p + (1 - GAMMA) * u
        v = GAMMA * v_p + (1 - GAMMA) * v

    if u_arr is None:
        u_arr = np.empty((ITERS + 1, u.shape[0], u.shape[1]))
        v_arr = np.empty((ITERS + 1, v.shape[0], v.shape[1]))

    u_arr[j] = u
    v_arr[j] = v

    old_psi = psi_real

print("velocity field time:", time.time() - start)
# Divergence
print("Computing divergence...")

div_arr = np.empty_like(u_arr)

for j in range(ITERS + 1):
    du_dx = np.gradient(u_arr[j], dX, axis=1)
    dv_dy = np.gradient(v_arr[j], dY, axis=0)
    div_arr[j] = du_dx + dv_dy

# Particles

np.random.seed(SEED)

times = np.array([t0 + j * DT for j in range(ITERS + 1)])

x_range = (exes[0], exes[-1])
y_range = (whys[0], whys[-1])

xmin, xmax = x_range
ymin, ymax = y_range

lx_box = xmax - xmin
ly_box = ymax - ymin

if DISTRIBUTE == "random":
    square_x = np.random.uniform(min(x_range), max(x_range), Nx * Ny)
    square_y = np.random.uniform(min(y_range), max(y_range), Nx * Ny)

elif DISTRIBUTE == "linspace":
    square_x = np.linspace(min(x_range), max(x_range), Nx)
    square_y = np.linspace(min(y_range), max(y_range), Ny)
    square_x, square_y = rkm.pointsquare(square_x, square_y)

# Interpolation

def interpolatify_u(idx):
    return spi.RegularGridInterpolator((whys, exes), u_arr[idx], METHOD)


def interpolatify_v(idx):
    return spi.RegularGridInterpolator((whys, exes), v_arr[idx], METHOD)


def interpolatify_div(idx):
    return spi.RegularGridInterpolator((whys, exes), div_arr[idx], METHOD)


def clever_interpolate(get, t, x, y):
    if t >= ITERS * DT + t0:
        t = ITERS * DT + t0

    float_iters = (t - t0) / DT
    below = int(np.floor(float_iters))
    above = int(np.ceil(float_iters))

    if below == above:
        return get(below)((y, x)) * SCALE_FACTOR

    factor = float_iters - below

    return (
        factor * get(above)((y, x))
        + (1 - factor) * get(below)((y, x))
    ) * SCALE_FACTOR


def wrapper_u(t, x, y):
    x = x_range[0] + np.mod(x - x_range[0], x_range[1] - x_range[0])
    y = y_range[0] + np.mod(y - y_range[0], y_range[1] - y_range[0])
    return clever_interpolate(interpolatify_u, t, x, y)


def wrapper_v(t, x, y):
    x = x_range[0] + np.mod(x - x_range[0], x_range[1] - x_range[0])
    y = y_range[0] + np.mod(y - y_range[0], y_range[1] - y_range[0])
    return clever_interpolate(interpolatify_v, t, x, y)


def wrapper_div(t, x, y):
    x = x_range[0] + np.mod(x - x_range[0], x_range[1] - x_range[0])
    y = y_range[0] + np.mod(y - y_range[0], y_range[1] - y_range[0])
    return clever_interpolate(interpolatify_div, t, x, y)

# Trajectories

print("Running trajectories...")
start = time.time()

history = rkm.runge_single(
    t0,
    np.array(square_x),
    np.array(square_y),
    wrapper_u,
    wrapper_v,
    ITERS,
    DT,
    ONLY_EPS
)

print("trajectory time:", time.time() - start)

# Concentration

print("Computing concentration...")

time_hist = np.array([step[0] for step in history])
x_hist = np.array([step[1] for step in history])
y_hist = np.array([step[2] for step in history])

logC_hist = np.zeros_like(x_hist)

for n in range(len(time_hist) - 1):

    t_old = time_hist[n]
    t_new = time_hist[n + 1]

    x_old = x_hist[n]
    y_old = y_hist[n]

    x_new = x_hist[n + 1]
    y_new = y_hist[n + 1]

    div_old = wrapper_div(t_old, x_old, y_old)
    div_new = wrapper_div(t_new, x_new, y_new)

    logC_hist[n + 1] = logC_hist[n] - 0.5 * (div_old + div_new) * DT

C_hist = np.exp(logC_hist)


print("Extracting cluster centres...")

cluster_centres_by_frame = []
cluster_masses_by_frame = []
cluster_counts = np.zeros(len(time_hist), dtype=int)

for n in range(len(time_hist)):

    clusters = extract_clusters_at_frame(
        n,
        x_hist,
        y_hist,
        C_hist,
        time_hist,
        xmin,
        xmax,
        ymin,
        ymax,
        lx_box,
        ly_box,
        CLUSTER_THRESHOLD,
        EPS,
        MIN_SAMPLES
    )

    cluster_counts[n] = len(clusters)

    if len(clusters) == 0:
        cluster_centres_by_frame.append(np.empty((0, 2)))
        cluster_masses_by_frame.append(np.empty((0,)))
    else:
        centres = np.array([[cl["x_cm"], cl["y_cm"]] for cl in clusters])
        masses = np.array([cl["mass"] for cl in clusters])

        cluster_centres_by_frame.append(centres)
        cluster_masses_by_frame.append(masses)

    if n % 100 == 0:
        print(
            f"step {n:4d} | "
            f"t={time_hist[n]:7.2f} days | "
            f"clusters={cluster_counts[n]}"
        )

fig, ax = plt.subplots(figsize=(7, 7))

first_centres = cluster_centres_by_frame[0]
first_masses = cluster_masses_by_frame[0]

scat = ax.scatter(
    first_centres[:, 0] if len(first_centres) else [],
    first_centres[:, 1] if len(first_centres) else [],
    s=20,
    c=np.log10(first_masses + 1e-12) if len(first_masses) else [],
    cmap="viridis"
)

cbar = plt.colorbar(scat, ax=ax)
cbar.set_label(r"$\log_{10}(\mathrm{cluster\ mass})$")

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal")
ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")

title = ax.set_title("")

frame_indices = np.linspace(
    0,
    len(time_hist) - 1,
    TOTAL_FRAMES,
    dtype=int
)

interval = ANIMATION_SECONDS * 1000 / TOTAL_FRAMES


def update(frame):
    centres = cluster_centres_by_frame[frame]
    masses = cluster_masses_by_frame[frame]

    if len(centres) == 0:
        scat.set_offsets(np.empty((0, 2)))
        scat.set_array(np.array([]))
    else:
        scat.set_offsets(centres)
        scat.set_array(np.log10(masses + 1e-12))

    title.set_text(
        f"Cluster centres, gamma={GAMMA}, "
        f"C>{CLUSTER_THRESHOLD}, t={time_hist[frame]:.2f} days, "
        f"N={cluster_counts[frame]}"
    )

    return scat, title


ani = FuncAnimation(
    fig,
    update,
    frames=frame_indices,
    interval=interval,
    blit=False
)

if SAVE_GIF:
    ani.save(
        f"cluster_centres_dots_gamma_{GAMMA}.gif",
        writer="pillow",
        fps=30
    )

plt.show()

# Track cluster centres

print("Tracking cluster centres...")

tracks = track_cluster_centres(
    cluster_centres_by_frame,
    cluster_masses_by_frame,
    time_hist,
    lx_box,
    ly_box,
    TRACKING_MAX_DIST
)

tracks = [tr for tr in tracks if len(tr) >= MIN_TRACK_LENGTH]

print("number of valid tracks =", len(tracks))

print("Making cluster centre trajectory animation...")

track_times = []
track_xs = []
track_ys = []
track_masses = []

for tr in tracks:
    t = np.array([p["time"] for p in tr])
    centres = np.array([p["centre"] for p in tr])
    masses = np.array([p["mass"] for p in tr])

    xs = centres[:, 0]
    ys = centres[:, 1]

    track_times.append(t)
    track_xs.append(xs)
    track_ys.append(ys)
    track_masses.append(masses)


def plot_trajectories_until(t_plot, save_name=None):
    fig, ax = plt.subplots(figsize=(7, 7))

    for i in range(len(tracks)):
        t = track_times[i]
        xs = track_xs[i]
        ys = track_ys[i]

        mask = t <= t_plot

        if not np.any(mask):
            continue

        x_plot = xs[mask].copy()
        y_plot = ys[mask].copy()

        for k in range(1, len(x_plot)):
            dist = periodic_distance(
                np.array([x_plot[k - 1], y_plot[k - 1]]),
                np.array([x_plot[k], y_plot[k]]),
                lx_box,
                ly_box
            )

            if dist > TRACKING_MAX_DIST:
                x_plot[k] = np.nan
                y_plot[k] = np.nan

        ax.plot(x_plot, y_plot, linewidth=1.0, alpha=0.7)

        ax.scatter(
            x_plot[-1],
            y_plot[-1],
            s=18
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(
        f"Cluster centre trajectories up to t = {t_plot:.0f} days, gamma={GAMMA}"
    )

    ax.grid(True)

    if save_name is not None:
        plt.savefig(save_name, dpi=300, bbox_inches="tight")

    return fig, ax


# Save snapshots
plot_trajectories_until(
    500,
    save_name=f"cluster_centre_trajectories_t500_gamma_{GAMMA}.png"
)

plot_trajectories_until(
    1000,
    save_name=f"cluster_centre_trajectories_t1000_gamma_{GAMMA}.png"
)



fig_traj, ax_traj = plt.subplots(figsize=(7, 7))

ax_traj.set_xlim(xmin, xmax)
ax_traj.set_ylim(ymin, ymax)
ax_traj.set_aspect("equal")
ax_traj.set_xlabel("x (km)")
ax_traj.set_ylabel("y (km)")
ax_traj.grid(True)

traj_title = ax_traj.set_title("")

traj_lines = []
for _ in tracks:
    line, = ax_traj.plot([], [], linewidth=1.0, alpha=0.7)
    traj_lines.append(line)

current_dots = ax_traj.scatter([], [], s=25)

traj_frame_times = np.linspace(
    time_hist[0],
    time_hist[-1],
    TOTAL_FRAMES
)

traj_interval = ANIMATION_SECONDS * 1000 / TOTAL_FRAMES


def update_traj(frame_time):

    current_points = []

    for i in range(len(tracks)):

        t = track_times[i]
        xs = track_xs[i]
        ys = track_ys[i]

        mask = t <= frame_time

        if not np.any(mask):
            traj_lines[i].set_data([], [])
            continue

        x_plot = xs[mask].copy()
        y_plot = ys[mask].copy()

        for k in range(1, len(x_plot)):
            dist = periodic_distance(
                np.array([x_plot[k - 1], y_plot[k - 1]]),
                np.array([x_plot[k], y_plot[k]]),
                lx_box,
                ly_box
            )

            if dist > TRACKING_MAX_DIST:
                x_plot[k] = np.nan
                y_plot[k] = np.nan

        traj_lines[i].set_data(x_plot, y_plot)

        current_points.append([
            xs[mask][-1],
            ys[mask][-1]
        ])

    if len(current_points) > 0:
        current_dots.set_offsets(np.array(current_points))
    else:
        current_dots.set_offsets(np.empty((0, 2)))

    traj_title.set_text(
        f"Cluster centre trajectories, gamma={GAMMA}, "
        f"t={frame_time:.1f} days"
    )

    return traj_lines + [current_dots, traj_title]


ani_traj = FuncAnimation(
    fig_traj,
    update_traj,
    frames=traj_frame_times,
    interval=traj_interval,
    blit=False
)

if SAVE_GIF:
    ani_traj.save(
        f"cluster_centre_trajectories_gamma_{GAMMA}.gif",
        writer="pillow",
        fps=30
    )

plt.show()

# Compute mass centre drift

print("Computing mass centre drift...")

track_mean_u = []
track_mean_v = []
track_mean_speed = []
track_mean_mass = []

for tr in tracks:

    times_track = np.array([p["time"] for p in tr])
    centres = np.array([p["centre"] for p in tr])
    masses = np.array([p["mass"] for p in tr])

    xs = centres[:, 0]
    ys = centres[:, 1]

    xs_unwrapped = (
        np.unwrap(2 * np.pi * (xs - xmin) / lx_box)
        * lx_box / (2 * np.pi)
        + xmin
    )

    ys_unwrapped = (
        np.unwrap(2 * np.pi * (ys - ymin) / ly_box)
        * ly_box / (2 * np.pi)
        + ymin
    )

    u_cm = np.gradient(xs_unwrapped, times_track)
    v_cm = np.gradient(ys_unwrapped, times_track)
    speed_cm = np.sqrt(u_cm**2 + v_cm**2)

    track_mean_u.append(np.average(u_cm, weights=masses))
    track_mean_v.append(np.average(v_cm, weights=masses))
    track_mean_speed.append(np.average(speed_cm, weights=masses))
    track_mean_mass.append(np.mean(masses))

track_mean_u = np.array(track_mean_u)
track_mean_v = np.array(track_mean_v)
track_mean_speed = np.array(track_mean_speed)
track_mean_mass = np.array(track_mean_mass)

overall_u_drift = np.sum(track_mean_mass * track_mean_u) / np.sum(track_mean_mass)
overall_v_drift = np.sum(track_mean_mass * track_mean_v) / np.sum(track_mean_mass)
overall_speed_drift = np.sum(track_mean_mass * track_mean_speed) / np.sum(track_mean_mass)

print("overall mass centre drift u =", overall_u_drift)
print("overall mass centre drift v =", overall_v_drift)
print("overall mass centre drift speed =", overall_speed_drift)

# Plot mass centre drift per track

plt.figure(figsize=(6, 4))

plt.scatter(
    track_mean_u,
    track_mean_v,
    s=20,
    c=np.log10(track_mean_mass + 1e-12),
    cmap="viridis"
)

plt.axhline(0, linestyle="--", linewidth=0.8)
plt.axvline(0, linestyle="--", linewidth=0.8)

plt.colorbar(label=r"$\log_{10}(\mathrm{mean\ track\ mass})$")

plt.xlabel(r"$u_{\mathrm{cm}}$")
plt.ylabel(r"$v_{\mathrm{cm}}$")
plt.title(f"Mass centre drift per cluster track, gamma={GAMMA}")

plt.grid(True)

plt.savefig(
    f"mass_centre_drift_scatter_gamma_{GAMMA}.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Plot distribution of drift components

plt.figure(figsize=(6, 4))

plt.hist(track_mean_u, bins=30, alpha=0.6, label=r"$u_{\mathrm{cm}}$")
plt.hist(track_mean_v, bins=30, alpha=0.6, label=r"$v_{\mathrm{cm}}$")

plt.axvline(overall_u_drift, linestyle="--", label="mean u drift")
plt.axvline(overall_v_drift, linestyle=":", label="mean v drift")

plt.xlabel("drift velocity")
plt.ylabel("count")
plt.title(f"Distribution of cluster mass centre drift, gamma={GAMMA}")

plt.legend()
plt.grid(True)

plt.savefig(
    f"mass_centre_drift_distribution_gamma_{GAMMA}.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Plot number of clusters over time

plt.figure(figsize=(6, 4))
plt.plot(time_hist, cluster_counts)

plt.xlabel("time (day)")
plt.ylabel("number of clusters")
plt.title(
    f"Number of clusters, gamma={GAMMA}, "
    f"C>{CLUSTER_THRESHOLD}, eps={EPS}"
)

plt.grid(True)

plt.savefig(
    f"number_of_clusters_gamma_{GAMMA}.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()