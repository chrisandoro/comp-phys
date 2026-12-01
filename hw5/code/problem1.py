import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
from scipy.linalg import solve_banded

dt = 1e-18                 # Time step (s)
hbar = 1.054571817e-34     # Reduced Planck constant (J s)
L = 1e-8                   # Length of box (m)
M = 9.109e-31              # Electron mass (kg)
N = 1000                   # Number of spatial intervals

dx = L / N
total_steps = 20000

a1 = 1 + 1j*hbar*dt/(2*M*dx**2)
a2 = -1j*hbar*dt/(4*M*dx**2)

b1 = 1 - 1j*hbar*dt/(2*M*dx**2)
b2 = 1j*hbar*dt/(4*M*dx**2)

def ksi0(x):
    x0 = L/2
    sigma = 1e-10
    k = 5e10

    return (
        np.exp(-(x-x0)**2/(2*sigma**2))
        * np.exp(1j*k*x)
    )

x = np.linspace(0, L, N+1)
ksi = ksi0(x).astype(complex)

ksi[0] = 0
ksi[N] = 0

A = np.zeros((3, N-1), dtype=complex)

A[0, 1:] = a2
A[1, :] = a1
A[2, :-1] = a2

states = [ksi.copy()]
snapshot_steps = [0, 400, 800, 1200, 1600, 2000]

snapshots = {0: ksi.copy()}

for step in range(1, total_steps + 1):

    v = (
        b1 * ksi[1:N]
        + b2 * (ksi[2:N+1] + ksi[0:N-1])
    )

    ksi[1:N] = solve_banded((1, 1), A, v)

    if step % 10 == 0:
        states.append(ksi.copy())

    if step in snapshot_steps:
        snapshots[step] = ksi.copy()

print("Time evolution completed!")
print("Total time:", total_steps * dt, "seconds")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for ax, step in zip(axes.flat, snapshot_steps):

    ax.plot(x * 1e9, np.real(snapshots[step]))

    ax.set_title(
        f"Step {step}\nt = {step*dt:.2e} s"
    )

    ax.set_xlabel("Position")
    ax.set_ylabel(r"Re[$\psi(x,t)$]")

    ax.set_xlim(0, L*1e9)

fig.suptitle(
    "Evolution of the Real Part of the Wavefunction",
    fontsize=15
)

plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 5))

line, = ax.plot(
    x * 1e9,
    np.real(states[0]),
    linewidth=2
)

ax.set_xlim(0, L*1e9)
ax.set_ylim(-1.2, 1.2)

ax.set_xlabel("Position")
ax.set_ylabel(r"Re[$\psi(x,t)$]")

title = ax.set_title("Time evolution of the wavefunction")

def update(frame):

    line.set_ydata(np.real(states[frame]))
    step = frame * 10
    t = step * dt

    title.set_text(
        f"Wavefunction evolution: step {step}, t = {t:.2e} s"
    )

    return line, title

ani = FuncAnimation(
    fig,
    update,
    frames=len(states),
    interval=40,
    blit=False,
    cache_frame_data=False
)

plt.close(fig)
display(HTML(ani.to_jshtml()))

plt.figure(figsize=(10, 5))
plt.plot(x*1e9, np.real(ksi), label="Real part")
plt.plot(x*1e9, np.imag(ksi), label="Imaginary part")
plt.xlabel("Position")
plt.ylabel("Wavefunction")
plt.title(f"Wavefunction after {total_steps} time steps")
plt.legend()
plt.show()
