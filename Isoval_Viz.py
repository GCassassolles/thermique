import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# 1. SOLVEUR TDMA (Inchangé)
# ==============================================================================


def solve_tdma(a, b, c, d):
    n = len(d)
    c_prime = np.zeros(n-1)
    d_prime = np.zeros(n)

    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]

    for i in range(1, n-1):
        temp = b[i] - a[i-1] * c_prime[i-1]
        c_prime[i] = c[i] / temp
        d_prime[i] = (d[i] - a[i-1] * d_prime[i-1]) / temp

    d_prime[n-1] = (d[n-1] - a[n-2] * d_prime[n-2]) / \
        (b[n-1] - a[n-2] * c_prime[n-2])

    x = np.zeros(n)
    x[n-1] = d_prime[n-1]
    for i in range(n-2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i+1]
    return x


# ==============================================================================
# 2. PARAMÈTRES (Retour au cas général T1 != T2)
# ==============================================================================
Lx, Ly = 1.0, 1.0
alpha = 1e-4

T0 = 20.0      # Température initiale
T1 = 60.0     # FACE DU BAS (Source chaude)
T2 = 40.0      # AUTRES FACES (Murs froids)

Nx, Ny = 50, 50
dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)

t_final = 200.0
dt = 0.5
Nt = int(t_final / dt)

rx = alpha * (dt / 2.0) / (dx**2)
ry = alpha * (dt / 2.0) / (dy**2)

# ==============================================================================
# 3. INITIALISATION
# ==============================================================================
T = np.ones((Ny, Nx)) * T0
T_half = np.copy(T)


def apply_bcs(field, t_bottom, t_others):
    """Applique les conditions aux limites"""
    # Ordre d'application important pour les coins :
    # Ici on applique d'abord le bas, puis les côtés.
    # Les coins inférieurs seront donc à la température des côtés (t_others).

    field[0, :] = t_bottom  # Bas (y=0)
    field[-1, :] = t_others  # Haut (y=Ly)
    field[:, 0] = t_others  # Gauche (x=0)
    field[:, -1] = t_others  # Droite (x=Lx)


# Application initiale
apply_bcs(T, T1, T2)

# Matrices (constantes)
diag_x = (1 + 2 * rx) * np.ones(Nx - 2)
lower_x = -rx * np.ones(Nx - 3)
upper_x = -rx * np.ones(Nx - 3)

diag_y = (1 + 2 * ry) * np.ones(Ny - 2)
lower_y = -ry * np.ones(Ny - 3)
upper_y = -ry * np.ones(Ny - 3)

# ==============================================================================
# 4. BOUCLE ADI
# ==============================================================================
start_time = time.time()

for n in range(Nt):
    # --- Étape 1 : Implicite X ---
    for j in range(1, Ny - 1):
        rhs = ry * T[j-1, 1:-1] + (1 - 2*ry) * T[j, 1:-1] + ry * T[j+1, 1:-1]
        rhs[0] += rx * T[j, 0]
        rhs[-1] += rx * T[j, -1]
        T_half[j, 1:-1] = solve_tdma(lower_x, diag_x, upper_x, rhs)

    apply_bcs(T_half, T1, T2)

    # --- Étape 2 : Implicite Y ---
    for i in range(1, Nx - 1):
        rhs = rx * T_half[1:-1, i-1] + \
            (1 - 2*rx) * T_half[1:-1, i] + rx * T_half[1:-1, i+1]
        rhs[0] += ry * T_half[0, i]
        rhs[-1] += ry * T_half[-1, i]
        T[1:-1, i] = solve_tdma(lower_y, diag_y, upper_y, rhs)

    apply_bcs(T, T1, T2)  # Sécurité pour la fin de tour

print(f"Calcul terminé en {time.time() - start_time:.3f} s")

# ==============================================================================
# 5. VISUALISATION ADAPTATIVE
# ==============================================================================
X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))

plt.figure(figsize=(8, 7))
ax = plt.gca()
ax.set_aspect('equal')  # Indispensable pour la géométrie correcte

# 1. Carte de chaleur (Fond)
# On détermine min et max pour caler les couleurs
vmin_plot = min(T0, T2)
vmax_plot = T1
cf = plt.contourf(X, Y, T, 60, cmap='inferno', vmin=vmin_plot, vmax=vmax_plot)
cbar = plt.colorbar(cf, label='Température (°C)', fraction=0.046, pad=0.04)

# 2. Isothermes (Lignes)
# Calcul dynamique des niveaux : on veut environ 15 lignes réparties entre le min et le max
levels_iso = np.linspace(np.min(T), np.max(T), 15)
# On force les entiers si possible pour la lisibilité
levels_iso = np.unique(levels_iso.astype(int))

cs = plt.contour(X, Y, T, levels=levels_iso,
                 colors='white', linewidths=0.7, alpha=0.8)
plt.clabel(cs, inline=True, fontsize=8, fmt='%d°C')

# Annotations
plt.title(
    f'Diffusion Thermique (ADI)\nT_bas={T1}°C, T_bords={T2}°C', fontsize=12)
plt.xlabel('x (m)')
plt.ylabel('y (m)')

# Indication visuelle des sources
plt.text(Lx/2, -0.06*Ly, 'Source Chaude (T1)',
         ha='center', color='red', fontweight='bold')
plt.text(Lx/2, 1.02*Ly, 'Mur Froid (T2)', ha='center', color='blue')

plt.tight_layout()
plt.show()
