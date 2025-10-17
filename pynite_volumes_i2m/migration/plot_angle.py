import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

# Angle theta en radians (angle négatif)
theta = -np.pi / 4  # -45 degrés

# Convertir theta en degrés pour plus de clarté
theta_degrees = np.degrees(theta)

# Calculer l'angle complémentaire pour affichage
if theta_degrees < 0:
    complementary_angle = -theta_degrees
else:
    complementary_angle = 360 - theta_degrees

# Coordonnées de la première ligne (axe x)
x1, y1 = [0, 1], [0, 0]

# Coordonnées de la deuxième ligne (angle theta par rapport à l'axe x)
x2 = [0, np.cos(theta)]
y2 = [0, np.sin(theta)]

# Créer la figure et les axes
fig, ax = plt.subplots()

# Tracer la première ligne (axe x)
ax.plot(x1, y1, 'k', label='Axe X',lw=10)

# Tracer la deuxième ligne (angle theta)
ax.plot(x2, y2, 'k', label=f'Angle θ = {theta_degrees:.1f}°',lw=10)

# Ajouter une annotation pour l'angle complémentaire
ax.text(0.5 * np.cos(np.radians(complementary_angle / 2)), 
        0.5 * np.sin(np.radians(complementary_angle / 2)),
        f'θ = {complementary_angle:.1f}°',
        horizontalalignment='center',
        verticalalignment='center',fontsize=100)

# Ajouter un arc pour représenter l'angle complémentaire
arc_start_angle = 0 if theta_degrees >= 0 else theta_degrees
arc_end_angle = complementary_angle if theta_degrees >= 0 else 0
arc = Arc((0, 0), 0.5, 0.5, angle=0, theta1=arc_start_angle, theta2=arc_end_angle, color='k', linestyle='-',lw=10)
ax.add_patch(arc)

# Configurer les limites des axes pour recentrer le graphique
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)


# Ajouter une grille et une légende
ax.grid(False)
ax.legend()

# Assurer que les axes soient de taille égale
ax.set_aspect('equal')

# Ajouter les labels des axes
ax.set_xlabel('X')
ax.set_ylabel('Y')

# Afficher le graphique
plt.show()