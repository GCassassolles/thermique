import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import time

# ==============================================================================
# 1. DÉFINITION DES FONCTIONS (Réutilisées)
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


def analytical_solution_rect(X, Y, Lx, Ly, T1, T2, n_terms=100):
    T_ana = np.zeros_like(X)
    const_factor = 4 * (T1 - T2) / np.pi
    for n in range(n_terms):
        term_n = 2 * n + 1
        sin_x = np.sin(term_n * np.pi * X / Lx)
        num_sinh = np.sinh(term_n * np.pi * (Ly - Y) / Lx)
        den_sinh = np.sinh(term_n * np.pi * Ly / Lx)
        T_ana += (1 / term_n) * sin_x * (num_sinh / den_sinh)
    return T2 + const_factor * T_ana


def run_adi_simulation(Nx, Ny):
    """Exécute une simulation ADI complète pour un maillage donné"""
    Lx, Ly = 1.0, 1.0
    alpha_diff = 1e-4
    T1, T2 = 100.0, 20.0
    dx, dy = Lx/(Nx-1), Ly/(Ny-1)

    # On force la convergence vers l'état stationnaire
    t_final = 5000.0
    # Pas de temps assez grand (permis par ADI) pour aller vite vers l'équilibre
    dt = 5.0
    Nt = int(t_final / dt)

    rx = alpha_diff * (dt / 2.0) / (dx**2)
    ry = alpha_diff * (dt / 2.0) / (dy**2)

    # Initialisation
    T = np.ones((Ny, Nx)) * 20.0
    T_half = np.copy(T)

    # Coefficients matrices (constants)
    diag_x = (1 + 2*rx)*np.ones(Nx-2)
    lower_x = -rx*np.ones(Nx-3)
    upper_x = -rx*np.ones(Nx-3)
    diag_y = (1 + 2*ry)*np.ones(Ny-2)
    lower_y = -ry*np.ones(Ny-3)
    upper_y = -ry*np.ones(Ny-3)

    # CL
    T[0, :] = T1
    T[-1, :] = T2
    T[:, 0] = T2
    T[:, -1] = T2

    # Boucle
    for n in range(Nt):
        # Step 1
        for j in range(1, Ny - 1):
            rhs = ry*T[j-1, 1:-1] + (1-2*ry)*T[j, 1:-1] + ry*T[j+1, 1:-1]
            rhs[0] += rx*T[j, 0]
            rhs[-1] += rx*T[j, -1]
            T_half[j, 1:-1] = solve_tdma(lower_x, diag_x, upper_x, rhs)
        T_half[0, :] = T1
        T_half[-1, :] = T2
        T_half[:, 0] = T2
        T_half[:, -1] = T2

        # Step 2
        for i in range(1, Nx - 1):
            rhs = rx*T_half[1:-1, i-1] + \
                (1-2*rx)*T_half[1:-1, i] + rx*T_half[1:-1, i+1]
            rhs[0] += ry*T_half[0, i]
            rhs[-1] += ry*T_half[-1, i]
            T[1:-1, i] = solve_tdma(lower_y, diag_y, upper_y, rhs)

    return T, dx


# ==============================================================================
# 2. BOUCLE DE CONVERGENCE EN MAILLAGE
# ==============================================================================
# Liste des résolutions à tester (N points par coté)
mesh_sizes = [11, 21, 31, 41, 51, 61, 81, 91, 101, 121, 151]
h_values = []
errors_L2 = []

Lx, Ly = 1.0, 1.0
T1, T2 = 100.0, 20.0

print(f"{'Nx':^10} | {'h (m)':^10} | {'Erreur L2':^15}")
print("-" * 40)

for N in mesh_sizes:
    # 1. Résolution Numérique
    T_num, h = run_adi_simulation(N, N)

    # 2. Solution Analytique (sur le même maillage)
    X, Y = np.meshgrid(np.linspace(0, Lx, N), np.linspace(0, Ly, N))
    T_ana = analytical_solution_rect(X, Y, Lx, Ly, T1, T2, n_terms=100)

    # 3. Calcul de la norme L2 (RMS Error)
    # On exclut les bords pour éviter les biais liés aux CL imposées
    # La norme L2 discrète est approximée par la racine de la moyenne des carrés
    diff = T_num[1:-1, 1:-1] - T_ana[1:-1, 1:-1]
    error = np.sqrt(np.mean(diff**2))

    h_values.append(h)
    errors_L2.append(error)

    print(f"{N:^10} | {h:.5f}    | {error:.5e}")

# ==============================================================================
# 3. ANALYSE ET TRACÉ (RÉGRESSION)
# ==============================================================================
# Passage en log
log_h = np.log(h_values)
log_e = np.log(errors_L2)

# Régression linéaire : log(E) = alpha * log(h) + log(C)
slope, intercept, r_value, p_value, std_err = linregress(log_h, log_e)
alpha = slope

print("-" * 40)
print(f"Ordre de convergence estimé (alpha) : {alpha:.4f}")

# Graphique
plt.figure(figsize=(8, 6))
plt.loglog(h_values, errors_L2, 'o-',
           label='Erreur Calculée', color='blue', linewidth=2)

# Tracé de la droite de pente théorique (pour comparer)
# On cale la droite théorique sur le dernier point
y_fit = np.exp(intercept) * np.array(h_values)**slope
plt.loglog(h_values, y_fit, '--', color='red',
           label=f'Fit: Pente = {alpha:.2f}')

plt.grid(True, which="both", ls="-")
plt.xlabel('Taille de maille h (m)')
plt.ylabel('Norme L2 de l\'Erreur (°C)')
plt.title('Étude de Convergence Spatiale (Méthode ADI)')
plt.legend()
plt.show()
