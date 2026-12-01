import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = 100
pts = np.loadtxt("../data/particles.dat")
print("N particles", len(pts), pts.min(0), pts.max(0))

rho = np.zeros((M, M))
lost = 0.0
u = pts - 0.5
i0 = np.floor(u).astype(int); d = u - i0
for ox in (0, 1):
    for oy in (0, 1):
        w = (d[:,0] if ox else 1-d[:,0]) * (d[:,1] if oy else 1-d[:,1])
        ii, jj = i0[:,0]+ox, i0[:,1]+oy
        ok = (ii>=0)&(ii<M)&(jj>=0)&(jj<M)
        np.add.at(rho, (ii[ok], jj[ok]), w[ok])
        lost += w[~ok].sum()
print("total charge on grid", rho.sum(), "outside:", lost)

plt.figure(figsize=(5,4.5))
plt.imshow(rho.T, origin="lower", extent=[0,M,0,M], cmap="viridis")
plt.colorbar(label=r"$\rho$ (e per cell)"); 
plt.xlabel("x"); 
plt.ylabel("y")
plt.tight_layout(); 
plt.savefig("fig_rho.png")

def jacobi(rho, tol=1e-10, maxit=10**6):
    phi = np.zeros((M+2, M+2)); new = phi.copy()
    for it in range(1, maxit+1):
        new[1:-1,1:-1] = 0.25*(phi[2:,1:-1]+phi[:-2,1:-1]+phi[1:-1,2:]+phi[1:-1,:-2] + rho)
        err = np.max(abs(new-phi)); phi, new = new, phi
        if err < tol: break
    return phi[1:-1,1:-1], it
phiJ, itJ = jacobi(rho)
print("Jacobi iterations", itJ)

plt.figure(figsize=(5,4.5))
plt.imshow(phiJ.T, origin="lower", extent=[0,M,0,M], cmap="inferno")
plt.colorbar(label=r"$\phi$ (units of $e/\epsilon_0$)"); 
plt.xlabel("x"); 
plt.ylabel("y")
plt.tight_layout(); 
plt.savefig("fig_phi.png")

I, J = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
red = ((I+J)%2==0)
def sor(omega, rho, tol=1e-10, maxit=60000):
    phi = np.zeros((M+2, M+2))
    for it in range(1, maxit+1):
        old = phi[1:-1,1:-1].copy()
        for mask in (red, ~red):
            nb = 0.25*(phi[2:,1:-1]+phi[:-2,1:-1]+phi[1:-1,2:]+phi[1:-1,:-2] + rho)
            c = phi[1:-1,1:-1]
            c[mask] = (1+omega)*nb[mask] - omega*c[mask]   # phi' = (1+w) phi_GS - w phi
        diff = np.max(abs(phi[1:-1,1:-1]-old))
        if not np.isfinite(diff) or diff > 1e6: return maxit, phi[1:-1,1:-1]   # diverged
        if diff < tol: return it, phi[1:-1,1:-1]
    return maxit, phi[1:-1,1:-1]

cache = {}
def cost(w):
    if w not in cache: cache[w] = sor(w, rho)[0]
    return cache[w]

z = (1+5**0.5)/2
x1, x4 = 0.0, 1.0
x2 = x4 - (x4-x1)/z; x3 = x1 + (x4-x1)/z
f2, f3 = cost(x2), cost(x3)
hist = [(x1, x2, x3, x4)]
while x4 - x1 > 1e-3:
    if f2 < f3: x4, x3, f3 = x3, x2, f2; x2 = x4 - (x4-x1)/z; f2 = cost(x2)
    else:       x1, x2, f2 = x2, x3, f3; x3 = x1 + (x4-x1)/z; f3 = cost(x3)
    hist.append((x1, x2, x3, x4))
hist = np.array(hist)
wopt = 0.5*(x1+x4)
print("steps", len(hist)-1, "bracket", x1, x4, "omega_opt", wopt, "evals", len(cache))
itopt, phiS = sor(wopt, rho)
print("iterations at opt:", itopt, " diff from Jacobi:", np.max(abs(phiS-phiJ)))
wth = 2/(1+np.sin(np.pi/(M+1))) - 1
print("theory omega:", wth, " iterations there:", sor(wth, rho)[0])
for k,v in sorted(cache.items()): print(round(k,5), v)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
n = np.arange(len(hist))
ax[0].fill_between(n, hist[:,0], hist[:,3], alpha=0.25, label="bracket $[x_1,x_4]$")
ax[0].plot(n, 0.5*(hist[:,0]+hist[:,3]), "o-", ms=3, label=r"estimate of $\omega$")
ax[0].set_xlabel("step of golden-ratio search"); ax[0].set_ylabel(r"$\omega$"); ax[0].set_ylim(0.8,1.0) if False else None
ax[0].legend(fontsize=8)
ks = np.array(sorted(cache)); 
ax[1].semilogy(ks, [cache[k] for k in ks], "o", ms=4)
ax[1].set_xlabel(r"$\omega$"); 
ax[1].set_ylabel("iterations")
plt.tight_layout(); 
plt.savefig("fig_omega.png")