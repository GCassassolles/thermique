import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# 1. PARAMÈTRES ET CONFIGURATION
# ==============================================================================
Lx, Ly = 1.0, 1.0
alpha = 1e-4

# Températures
T0 = 20.0      # Initiale
T1 = 100.0     # Source (Bas y=0)
T2 = 50.0      # Bords froids (Haut, Gauche, Droite)

# Maillage
Nx, Ny = 5, 5  # 51 points pour avoir un point milieu pile à x=0.5
dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)

# Temps : On vise l'état stationnaire
# Le temps caractéristique de diffusion est L^2 / alpha = 10000s
t_final = 15000.0
dt = 10.0          # Grand pas de temps permis par ADI
Nt = int(t_final / dt)

# Nombres de Fourier (ADI)
rx = alpha * (dt / 2.0) / (dx**2)
ry = alpha * (dt / 2.0) / (dy**2)

# ==============================================================================
# 2. SOLUTION ANALYTIQUE (Série de Fourier)
# ==============================================================================


def analytical_solution_rect(X, Y, Lx, Ly, T1, T2, n_terms=50):
    """
    Calcule la solution analytique stationnaire (formule fournie).
    X, Y : Maillages (meshgrid)
    n_terms : Nombre de termes de la somme infinie
    """
    T_ana = np.zeros_like(X)

    # Pré-calcul du facteur constant
    const_factor = 4 * (T1 - T2) / np.pi

    for n in range(n_terms):
        term_n = 2 * n + 1

        # Terme sinusoïdal en x
        sin_x = np.sin(term_n * np.pi * X / Lx)

        # Terme hyperbolique en y
        # sinh(A)/sinh(B). Attention aux débordements si B est très grand,
        # mais pour n=50 et L=1, numpy gère encore bien.
        num_sinh = np.sinh(term_n * np.pi * (Ly - Y) / Lx)
        den_sinh = np.sinh(term_n * np.pi * Ly / Lx)

        # Assemblage
        T_ana += (1 / term_n) * sin_x * (num_sinh / den_sinh)

    T_ana = T2 + const_factor * T_ana
    return T_ana

# ==============================================================================
# 3. RÉSOLUTION NUMÉRIQUE (ADI)
# ==============================================================================


def solve_tdma(a, b, c, d):
    n = len(d)
    c_prime = np.zeros(n-1)
    d_prime = np.zeros(n)
    c_prime[0] = c[0]/b[0]
    d_prime[0] = d[0]/b[0]
    for i in range(1, n-1):
        temp = b[i] - a[i-1]*c_prime[i-1]
        c_prime[i] = c[i]/temp
        d_prime[i] = (d[i] - a[i-1]*d_prime[i-1])/temp
    d_prime[n-1] = (d[n-1] - a[n-2]*d_prime[n-2]) / \
        (b[n-1] - a[n-2]*c_prime[n-2])
    x = np.zeros(n)
    x[n-1] = d_prime[n-1]
    for i in range(n-2, -1, -1):
        x[i] = d_prime[i] - c_prime[i]*x[i+1]
    return x


# Initialisation
T_num = np.ones((Ny, Nx)) * T0
T_half = np.copy(T_num)

# Application CL initiales
T_num[0, :] = T1
T_num[-1, :] = T2
T_num[:, 0] = T2
T_num[:, -1] = T2

# Matrices constantes
diag_x = (1 + 2*rx)*np.ones(Nx-2)
lower_x = -rx*np.ones(Nx-3)
upper_x = -rx*np.ones(Nx-3)
diag_y = (1 + 2*ry)*np.ones(Ny-2)
lower_y = -ry*np.ones(Ny-3)
upper_y = -ry*np.ones(Ny-3)

print("Calcul Numérique ADI en cours...")
start_time = time.time()

# Boucle Temporelle
for n in range(Nt):
    # Étape 1 : Implicite X
    for j in range(1, Ny - 1):
        rhs = ry*T_num[j-1, 1:-1] + \
            (1-2*ry)*T_num[j, 1:-1] + ry*T_num[j+1, 1:-1]
        rhs[0] += rx*T_num[j, 0]
        rhs[-1] += rx*T_num[j, -1]
        T_half[j, 1:-1] = solve_tdma(lower_x, diag_x, upper_x, rhs)

    # Mise à jour CL step 1
    T_half[0, :] = T1
    T_half[-1, :] = T2
    T_half[:, 0] = T2
    T_half[:, -1] = T2

    # Étape 2 : Implicite Y
    for i in range(1, Nx - 1):
        rhs = rx*T_half[1:-1, i-1] + \
            (1-2*rx)*T_half[1:-1, i] + rx*T_half[1:-1, i+1]
        rhs[0] += ry*T_half[0, i]
        rhs[-1] += ry*T_half[-1, i]
        T_num[1:-1, i] = solve_tdma(lower_y, diag_y, upper_y, rhs)

print(f"Numérique terminé en {time.time()-start_time:.2f} s")

# ==============================================================================
# 4. CALCUL ANALYTIQUE ET COMPARAISON
# ==============================================================================
X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))

print("Calcul Analytique en cours...")
T_ana = analytical_solution_rect(X, Y, Lx, Ly, T1, T2, n_terms=100)

# Calcul de l'erreur absolue (en °C)
# On exclut les bords pour le calcul de l'erreur moyenne car les CL sont exactes par définition
error_map = np.abs(T_num - T_ana)
mean_error = np.mean(error_map[1:-1, 1:-1])
max_error = np.max(error_map[1:-1, 1:-1])

print(f"Erreur Moyenne : {mean_error:.4f} °C")
print(f"Erreur Max (hors bords) : {max_error:.4f} °C")

# ==============================================================================
# 5. VISUALISATION COMPARATIVE
# ==============================================================================
fig = plt.figure(figsize=(14, 9))

# Plot 1: Solution Numérique
ax1 = fig.add_subplot(2, 2, 1)
cf1 = ax1.contourf(X, Y, T_num, 50, cmap='inferno', vmin=T2, vmax=T1)
plt.colorbar(cf1, ax=ax1, label='Temp (°C)')
ax1.set_title('Solution Numérique (ADI)')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_aspect('equal')

# Plot 2: Solution Analytique
ax2 = fig.add_subplot(2, 2, 2)
cf2 = ax2.contourf(X, Y, T_ana, 50, cmap='inferno', vmin=T2, vmax=T1)
plt.colorbar(cf2, ax=ax2, label='Temp (°C)')
ax2.set_title('Solution Analytique (Série Fourier)')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_aspect('equal')

# Plot 3: Carte d'Erreur
ax3 = fig.add_subplot(2, 2, 3)
cf3 = ax3.contourf(X, Y, error_map, 50, cmap='Reds')
plt.colorbar(cf3, ax=ax3, label='Erreur Absolue (°C)')
ax3.set_title(f'Carte d\'Erreur |Num - Ana|')
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_aspect('equal')

# Plot 4: Profil 1D au centre (x = Lx/2)
# C'est souvent le meilleur moyen de valider
ax4 = fig.add_subplot(2, 2, 4)
mid_index = Nx // 2
y_line = np.linspace(0, Ly, Ny)

ax4.plot(y_line, T_num[:, mid_index], 'o',
         label='Numérique (ADI)', markersize=4, color='red')
ax4.plot(y_line, T_ana[:, mid_index], '-',
         label='Analytique', linewidth=2, color='black')

ax4.set_title(f'Profil de Température à x = {Lx/2:.2f}m')
ax4.set_xlabel('Position y (m)')
ax4.set_ylabel('Température (°C)')
ax4.legend()
ax4.grid(True)

plt.tight_layout()
plt.show()
