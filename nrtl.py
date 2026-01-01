import numpy as np
import matplotlib.pyplot as plt

# ÉTAPE 1 : Définition de la fonction de calcul
# Cette fonction implémente les équations du modèle NRTL (Non-Random Two-Liquid).
# Elle nous permet de calculer l'écart à l'idéalité du mélange.
def nrtl_binary(x1, T, a12, a21, alpha):
    """
    Calcul des coefficients d'activité avec NRTL binaire
    """
    # définissons la fraction molaire du deuxième composant.
    # Comme la somme x1 + x2 doit être égale à 1, x2 est simplement le complément.
    x2 = 1 - x1
    
    # ÉTAPE 2 : Calcul des paramètres d'interaction binaire (tau)
    # Ces paramètres dépendent de l'énergie d'interaction (a) divisée par la température.
    tau12 = a12 / T
    tau21 = a21 / T
    
    # ÉTAPE 3 : Calcul des facteurs de Boltzmann (G)
    # Le paramètre alpha représente la "non-randomness" (le désordre) du mélange.
    # G12 et G21 sont des termes intermédiaires pour simplifier les équations finales.
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)
    
    # ÉTAPE 4 : Calcul des logarithmes des coefficients d'activité (ln_gamma)
    # on décompose la formule complexe en deux termes pour éviter les erreurs de calcul.
    
    # Pour le constituant 1 (Ethanol)
    term1_gamma1 = tau21 * (G21 / (x1 + x2 * G21))**2
    term2_gamma1 = tau12 * G12 / (x2 + x1 * G12)**2
    ln_gamma1 = x2**2 * (term1_gamma1 + term2_gamma1)
    
    # Pour le constituant 2 (Eau)
    term1_gamma2 = tau12 * (G12 / (x2 + x1 * G12))**2
    term2_gamma2 = tau21 * G21 / (x1 + x2 * G21)**2
    ln_gamma2 = x1**2 * (term1_gamma2 + term2_gamma2)
    
    # ÉTAPE 5 : Conversion du logarithme en coefficient réel
    # On utilise l'exponentielle car les formules NRTL donnent le résultat en 'ln'.
    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)
    
    return gamma1, gamma2

# ÉTAPE 6 : Initialisation des données du problème
# on utilise ici les paramètres spécifiques au système Ethanol(1)-Eau(2).
T = 298.15  # Température de 25°C convertie en Kelvin
a12 = -0.8009  # Paramètre d'interaction 1-2
a21 = 1239.5   # Paramètre d'interaction 2-1
alpha = 0.3    # Valeur classique du paramètre de non-randomness pour ce mélange

# ÉTAPE 7 : Création de la plage de composition
# Je génère 100 points allant de 0 à 1 pour simuler toutes les proportions possibles.
x1_range = np.linspace(0.001, 0.999, 100)

# Appel de ma fonction pour obtenir les valeurs de gamma correspondantes
gamma1_vals, gamma2_vals = nrtl_binary(x1_range, T, a12, a21, alpha)

# ÉTAPE 8 : Affichage des résultats numériques
# Je sélectionne quelques points stratégiques pour vérifier les calculs.
print("Résultats NRTL pour Ethanol(1)-Eau(2) à T = 25°C")
print("="*60)
print(f"{'x_ethanol':<12} {'gamma_ethanol':<15} {'gamma_eau':<15}")
print("-"*60)
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")

# ÉTAPE 9 : Calcul des coefficients à dilution infinie
# C'est une étape cruciale pour voir comment se comporte une molécule isolée dans un solvant pur.
gamma1_inf = nrtl_binary(0.001, T, a12, a21, alpha)[0]
gamma2_inf = nrtl_binary(0.999, T, a12, a21, alpha)[1]

print("\nCoefficients à dilution infinie :")
print(f"gamma_1^inf (éthanol dans eau) = {gamma1_inf:.4f}")
print(f"gamma_2^inf (eau dans éthanol) = {gamma2_inf:.4f}")

# ÉTAPE 10 : Visualisation graphique
# Pour mieux expliquer les résultats, j'ai tracé les courbes des coefficients d'activité.
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='gamma1 (Éthanol)')
plt.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='gamma2 (Eau)')

# Ajout d'une ligne horizontale à y=1 pour montrer la limite de l'idéalité (loi de Raoult)
plt.axhline(y=1, color='k', linestyle='--', alpha=0.3)

# Mise en forme du graphique (titres et étiquettes)
plt.xlabel('Fraction molaire éthanol, x1', fontsize=12)
plt.ylabel("Coefficient d'activité, gamma", fontsize=12)
plt.title('Coefficients d\'activité - Système Éthanol-Eau (NRTL, 25°C)', fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, max(gamma1_inf, gamma2_inf) * 1.1)

# Affichage final
plt.show()