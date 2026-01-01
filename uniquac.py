import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

# ÉTAPE 1 : Définition du modèle UNIQUAC
# Contrairement au modèle NRTL, UNIQUAC divise le coefficient d'activité en deux parties :
# 1. La partie "Combinatoire" (liée à la taille et à la forme des molécules)
# 2. La partie "Résiduelle" (liée aux forces d'interaction énergétique)
def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21):
    """
    Calcul des coefficients d'activité avec UNIQUAC binaire
    """
    z = 10  # Nombre de coordination (généralement fixé à 10 par convention)
    x2 = 1 - x1
    
    # ÉTAPE 2 : Calcul des fractions de volume (phi) et de surface (theta)
    # Ces paramètres géométriques sont calculés à partir des constantes r et q 
    # propres à chaque molécule (données par la littérature).
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)
    
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)
    
    # ÉTAPE 3 : Paramètres structurels intermédiaires (l)
    # Ces termes servent à corriger les différences de forme entre les molécules.
    l1 = (z/2) * (r1 - q1) - (r1 - 1)
    l2 = (z/2) * (r2 - q2) - (r2 - 1)
    
    # ÉTAPE 4 : Calcul de la partie combinatoire (Entropie de mélange)
    # Elle dépend uniquement de la géométrie des molécules.
    ln_gamma1_comb = np.log(phi1/x1) + (z/2) * q1 * np.log(theta1/phi1) + l1 - (phi1/x1) * (x1*l1 + x2*l2)
    ln_gamma2_comb = np.log(phi2/x2) + (z/2) * q2 * np.log(theta2/phi2) + l2 - (phi2/x2) * (x1*l1 + x2*l2)
    
    # ÉTAPE 5 : Calcul des paramètres d'interaction énergétique (tau)
    tau12 = np.exp(-a12 / T)
    tau21 = np.exp(-a21 / T)
    
    # ÉTAPE 6 : Calcul de la partie résiduelle (Enthalpie de mélange)
    # C'est ici qu'interviennent les énergies d'attraction/répulsion entre molécules.
    ln_gamma1_res = q1 * (1 - np.log(theta1 + theta2 * tau21) - theta1 / (theta1 + theta2 * tau21) - theta2 * tau12 / (theta2 + theta1 * tau12))
    ln_gamma2_res = q2 * (1 - np.log(theta2 + theta1 * tau12) - theta2 / (theta2 + theta1 * tau12) - theta1 * tau21 / (theta1 + theta2 * tau21))
    
    # ÉTAPE 7 : Somme des deux contributions
    # Le coefficient d'activité total est le produit des deux effets (donc la somme des ln).
    ln_gamma1 = ln_gamma1_comb + ln_gamma1_res
    ln_gamma2 = ln_gamma2_comb + ln_gamma2_res
    
    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)
    
    return gamma1, gamma2

# ÉTAPE 8 : Paramétrage du système Acétone(1) - Chloroforme(2)
T = 323.15  # Température de 50°C en Kelvin

# Paramètres r (volume) et q (surface) de Van der Waals
r1, q1 = 2.574, 2.336 # Acétone
r2, q2 = 2.870, 2.410 # Chloroforme

# Paramètres d'interaction énergétique binaire
a12 = -52.39
a21 = 340.35

# ÉTAPE 9 : Calcul sur toute la plage de composition
x1_range = np.linspace(0.001, 0.999, 100)
gamma1_vals, gamma2_vals = uniquac_binary(x1_range, T, r1, r2, q1, q2, a12, a21)

# ÉTAPE 10 : Affichage des résultats numériques
print("Résultats UNIQUAC pour Acétone(1)-Chloroforme(2) à T = 50°C")
print("="*60)
print(f"{'x_acétone':<12} {'gamma_acétone':<15} {'gamma_chloro':<15}")
print("-"*60)
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")

# ÉTAPE 11 : Vérification de la cohérence par la relation de Gibbs-Duhem
# Nous utilisons l'intégration de Simpson pour vérifier que l'aire sous les courbes est cohérente.
area1 = simpson(y=np.log(gamma1_vals), x=x1_range)
area2 = simpson(y=np.log(gamma2_vals), x=(1 - x1_range))
print(f"\nVérification Gibbs-Duhem :")
print(f"Différence d'aire : {abs(area1 - area2):.6f} (doit être proche de 0 pour valider le modèle)")

# ÉTAPE 12 : Graphiques
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Graphique 1 : Coefficients d'activité
ax1.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='gamma1 (Acétone)')
ax1.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='gamma2 (Chloroforme)')
ax1.axhline(y=1, color='k', linestyle='--', alpha=0.3)
ax1.set_xlabel('Fraction molaire acétone, x1', fontsize=11)
ax1.set_ylabel("Coefficient d'activité, gamma", fontsize=11)
ax1.set_title('UNIQUAC : Coefficients d\'activité', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Graphique 2 : Énergie de Gibbs excédentaire (GE/RT)
# Elle représente l'énergie supplémentaire du mélange par rapport à un mélange idéal.
GE_RT = x1_range * np.log(gamma1_vals) + (1 - x1_range) * np.log(gamma2_vals)
ax2.plot(x1_range, GE_RT, 'g-', linewidth=2)
ax2.set_xlabel('Fraction molaire acétone, x1', fontsize=11)
ax2.set_ylabel('GE/RT', fontsize=11)
ax2.set_title('UNIQUAC : Énergie de Gibbs excédentaire', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5) 
plt.tight_layout()
plt.savefig('uniquac_acetone_chloroforme.png', dpi=300, bbox_inches='tight')
plt.show()