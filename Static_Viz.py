import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# 1. FONCTION SOLVEUR TDMA (Thomas Algorithm)
# ==============================================================================


def solve_tdma(a, b, c, d):
    """
    Résout un système tridiagonal Ax = d.
    a: diagonale inférieure (taille N-1)
    b: diagonale principale (taille N)
    c: diagonale supérieure (taille N-1)
    d: second membre (taille N)
    Retourne x.
    """
    n = len(d)
    c_prime = np.zeros(n-1)
    d_prime = np.zeros(n)

    # Forward elimination
    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]

    for i in range(1, n-1):
        temp = b[i] - a[i-1] * c_prime[i-1]
        c_prime[i] = c[i] / temp
        d_prime[i] = (d[i] - a[i-1] * d_prime[i-1]) / temp

    d_prime[n-1] = (d[n-1] - a[n-2] * d_prime[n-2]) / \
        (b[n-1] - a[n-2] * c_prime[n-2])

    # Back substitution
    x = np.zeros(n)
    x[n-1] = d_prime[n-1]
    for i in range(n-2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i+1]

    return x


# ==============================================================================
# 2. PARAMÈTRES PHYSIQUES ET NUMÉRIQUES
# ==============================================================================
# Géométrie (Mètres)
Lx = 1.0
Ly = 1.0

# Propriétés thermiques
alpha = 1e-4  # Diffusivité thermique (m^2/s)

# Températures (Celsius)
T0 = 20.0     # Initiale partout
T1 = 100.0    # Face y=0 (Bas)
T2 = 70.0     # Faces x=0, x=Lx, y=Ly (Gauche, Droite, Haut)

# Maillage (Différent en x et y comme demandé)
Nx = 50       # Nombre de points en x
Ny = 50       # Nombre de points en y
dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)

# Temps
t_final = 200.0     # Durée simulation (s)
dt = 0.5            # Pas de temps (s)
Nt = int(t_final / dt)

# Nombres de Fourier (CFL pour la diffusion) sur le DEMI pas de temps
# Note: ADI divise le pas de temps par 2
rx = alpha * (dt / 2.0) / (dx**2)
ry = alpha * (dt / 2.0) / (dy**2)

print(f"Simulation ADI démarrée : {Nt} itérations.")
print(f"rx = {rx:.4f}, ry = {ry:.4f}")

# ==============================================================================
# 3. INITIALISATION
# ==============================================================================
# Grille de température T[y, x] (Attention aux indices numpy: ligne=y, col=x)
T = np.ones((Ny, Nx)) * T0
T_half = np.copy(T)  # Tableau intermédiaire pour le pas n+1/2

# Application des Conditions aux Limites (CL) initiales
# Bas (y=0) -> Indice j=0
T[0, :] = T1
# Haut (y=Ly) -> Indice j=Ny-1
T[-1, :] = T2
# Gauche (x=0) -> Indice i=0
T[:, 0] = T2
# Droite (x=Lx) -> Indice i=Nx-1
T[:, -1] = T2

# Pré-calcul des coefficients matriciels (constants car alpha et dt constants)
# Pour l'étape 1 (Implicite en X)
diag_x = (1 + 2 * rx) * np.ones(Nx - 2)
lower_x = -rx * np.ones(Nx - 3)
upper_x = -rx * np.ones(Nx - 3)

# Pour l'étape 2 (Implicite en Y)
diag_y = (1 + 2 * ry) * np.ones(Ny - 2)
lower_y = -ry * np.ones(Ny - 3)
upper_y = -ry * np.ones(Ny - 3)

# ==============================================================================
# 4. BOUCLE TEMPORELLE (ADI)
# ==============================================================================
start_time = time.time()

for n in range(Nt):

    # --- ÉTAPE 1 : Implicite en X, Explicite en Y (t -> t + dt/2) ---
    # On balaie ligne par ligne (j), pour les nœuds intérieurs en x (1 à Nx-2)
    for j in range(1, Ny - 1):
        # Construction du second membre (partie explicite en Y)
        # Termes en y au temps n : ry*T[j-1] + (1-2ry)*T[j] + ry*T[j+1]
        rhs = ry * T[j-1, 1:-1] + (1 - 2*ry) * T[j, 1:-1] + ry * T[j+1, 1:-1]

        # Ajout des conditions aux limites en X (Dirichlet) au second membre
        rhs[0] += rx * T[j, 0]      # CL Gauche (connue)
        rhs[-1] += rx * T[j, -1]    # CL Droite (connue)

        # Résolution du système tridiagonal
        T_half[j, 1:-1] = solve_tdma(lower_x, diag_x, upper_x, rhs)

    # Mise à jour des CL sur T_half (bien que non utilisées pour le calcul interne step 2, c'est plus propre)
    T_half[0, :] = T1
    T_half[-1, :] = T2
    T_half[:, 0] = T2
    T_half[:, -1] = T2

    # --- ÉTAPE 2 : Explicite en X, Implicite en Y (t + dt/2 -> t + dt) ---
    # On balaie colonne par colonne (i), pour les nœuds intérieurs en y (1 à Ny-2)
    for i in range(1, Nx - 1):
        # Construction du second membre (partie explicite en X avec T_half)
        # Termes en x au temps n+1/2 : rx*T[i-1] + (1-2rx)*T[i] + rx*T[i+1]
        rhs = rx * T_half[1:-1, i-1] + \
            (1 - 2*rx) * T_half[1:-1, i] + rx * T_half[1:-1, i+1]

        # Ajout des conditions aux limites en Y (Dirichlet) au second membre
        rhs[0] += ry * T_half[0, i]     # CL Bas (connue, T1)
        rhs[-1] += ry * T_half[-1, i]   # CL Haut (connue, T2)

        # Résolution du système tridiagonal
        T[1:-1, i] = solve_tdma(lower_y, diag_y, upper_y, rhs)

# Fin de la boucle temporelle
print(f"Calcul terminé en {time.time() - start_time:.3f} secondes.")

# ==============================================================================
# 5. VISUALISATION
# ==============================================================================
X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))

plt.figure(figsize=(8, 6))
# Contourf pour la carte de chaleur
cp = plt.contourf(X, Y, T, 50, cmap='inferno')
plt.colorbar(cp, label='Température (°C)')

# Annotations
plt.title(f'Distribution de Température (t = {t_final}s)\nADI Method')
plt.xlabel('x (m)')
plt.ylabel('y (m)')

# Indication des CL
plt.text(Lx/2, -0.05*Ly, f'T1={T1}°C',
         ha='center', color='red', fontweight='bold')
plt.text(Lx/2, 1.02*Ly, f'T2={T2}°C', ha='center', color='blue')
plt.text(-0.05*Lx, Ly/2, f'T2', va='center', color='blue')
plt.text(1.02*Lx, Ly/2, f'T2', va='center', color='blue')

plt.tight_layout()
plt.show()
