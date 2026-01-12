import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ==============================================================================
# 1. FONCTION SOLVEUR TDMA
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
# 2. PARAMÈTRES ET INITIALISATION
# ==============================================================================
Lx, Ly = 1.0, 1.0
alpha = 1e-4
T0 = 20.0
T1 = 100.0
T2 = 70.0

Nx, Ny = 40, 40
dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)

dt = 0.5
rx = alpha * (dt / 2.0) / (dx**2)
ry = alpha * (dt / 2.0) / (dy**2)

# Maillage
X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))

# Initialisation Température
T = np.ones((Ny, Nx)) * T0
T_half = np.copy(T)
# CL
T[0, :] = T1
T[-1, :] = T2
T[:, 0] = T2
T[:, -1] = T2

# Pré-calcul des matrices ADI
diag_x = (1 + 2 * rx) * np.ones(Nx - 2)
lower_x = -rx * np.ones(Nx - 3)
upper_x = -rx * np.ones(Nx - 3)

diag_y = (1 + 2 * ry) * np.ones(Ny - 2)
lower_y = -ry * np.ones(Ny - 3)
upper_y = -ry * np.ones(Ny - 3)

# ==============================================================================
# 3. CONFIGURATION DE L'ANIMATION
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 6))

# On prépare le contour initial.
# Note : Pour contourf, on ne peut pas juste faire .set_data, il faut redessiner.
cax = ax.contourf(X, Y, T, 50, cmap='inferno', vmin=T0, vmax=T1)
fig.colorbar(cax, label='Température (°C)')
txt_title = ax.set_title('')

# Nombre de pas de temps à calculer ENTRE chaque image (pour accélérer l'animation)
steps_per_frame = 5
total_frames = 200  # Nombre total d'images dans l'animation


def update(frame):
    global T, T_half

    # On fait plusieurs pas de calcul pour chaque image affichée
    for _ in range(steps_per_frame):
        # --- ÉTAPE 1 : Implicite en X ---
        for j in range(1, Ny - 1):
            rhs = ry * T[j-1, 1:-1] + (1 - 2*ry) * \
                T[j, 1:-1] + ry * T[j+1, 1:-1]
            rhs[0] += rx * T[j, 0]
            rhs[-1] += rx * T[j, -1]
            T_half[j, 1:-1] = solve_tdma(lower_x, diag_x, upper_x, rhs)

        T_half[0, :] = T1
        T_half[-1, :] = T2
        T_half[:, 0] = T2
        T_half[:, -1] = T2

        # --- ÉTAPE 2 : Implicite en Y ---
        for i in range(1, Nx - 1):
            rhs = rx * T_half[1:-1, i-1] + \
                (1 - 2*rx) * T_half[1:-1, i] + rx * T_half[1:-1, i+1]
            rhs[0] += ry * T_half[0, i]
            rhs[-1] += ry * T_half[-1, i]
            T[1:-1, i] = solve_tdma(lower_y, diag_y, upper_y, rhs)

    # Mise à jour graphique
    ax.clear()
    # On redessine le contourf
    ax.contourf(X, Y, T, 50, cmap='inferno', vmin=T0, vmax=T1)

    # On remet les titres et labels car ax.clear() les efface
    current_time = (frame * steps_per_frame * dt)
    ax.set_title(f'Diffusion Thermique ADI - t = {current_time:.1f} s')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')

    return ax,


print("Lancement de l'animation...")
ani = animation.FuncAnimation(
    fig, update, frames=total_frames, interval=50, repeat=False)

plt.show()
