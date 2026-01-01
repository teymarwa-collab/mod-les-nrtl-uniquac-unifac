import numpy as np
import matplotlib.pyplot as plt

# ÉTAPE 1 : Création d'une classe "Molécule"
# Pour organiser mon code, j'ai créé une classe qui permet de définir n'importe quelle
# molécule simplement en listant ses groupes fonctionnels.
class MoleculeUNIFAC:
    """Classe pour définir une molécule par ses groupes UNIFAC"""
    def __init__(self, name, groups):
        self.name = name
        self.groups = groups
        
        # ÉTAPE 2 : Paramètres de groupes (Valeurs tabulées)
        # Ces valeurs R (volume) et Q (surface) sont des constantes physiques 
        # pour chaque fragment de molécule.
        self.R_table = {
            'CH3': 0.9011, 'CH2': 0.6744, 'CH': 0.4469,
            'OH': 1.0000, 'H2O': 0.9200, 'CH3CO': 1.6724
        }
        self.Q_table = {
            'CH3': 0.848, 'CH2': 0.540, 'CH': 0.228,
            'OH': 1.200, 'H2O': 1.400, 'CH3CO': 1.488
        }

        # ÉTAPE 3 : Calcul des paramètres r et q de la molécule entière
        # On fait la somme des contributions de chaque groupe présent dans la molécule.
        # Par exemple, pour l'éthanol (CH3-CH2-OH), on additionne les R et Q de ces 3 groupes.
        self.r = sum(n * self.R_table[grp] for grp, n in groups.items())
        self.q = sum(n * self.Q_table[grp] for grp, n in groups.items())

    def __repr__(self):
        return f"Molecule({self.name}): r={self.r:.4f}, q={self.q:.4f}, groupes={self.groups}"

# ÉTAPE 4 : Calcul de la partie "Combinatoire"
# Comme dans UNIQUAC, cette partie traite de l'encombrement spatial et de la forme.
# Elle ne dépend pas de la température, mais uniquement de la taille des molécules.
def unifac_combinatorial(x1, mol1, mol2):
    x2 = 1 - x1
    z = 10 # Nombre de coordination standard
    
    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q
    
    # Fractions de volume (phi) et de surface (theta)
    phi1 = x1 * r1 / (x1*r1 + x2*r2)
    phi2 = x2 * r2 / (x1*r1 + x2*r2)
    theta1 = x1 * q1 / (x1*q1 + x2*q2)
    theta2 = x2 * q2 / (x1*q1 + x2*q2)
    
    # Paramètres de correction de forme (l)
    l1 = (z/2) * (r1 - q1) - (r1 - 1)
    l2 = (z/2) * (r2 - q2) - (r2 - 1)
    
    # Équations de la contribution combinatoire
    ln_gamma1_comb = (np.log(phi1/x1) + (z/2)*q1*np.log(theta1/phi1) + 
                      l1 - (phi1/x1)*(x1*l1 + x2*l2))
    ln_gamma2_comb = (np.log(phi2/x2) + (z/2)*q2*np.log(theta2/phi2) + 
                      l2 - (phi2/x2)*(x1*l1 + x2*l2))
    
    return ln_gamma1_comb, ln_gamma2_comb

# ÉTAPE 5 : Définition des molécules de notre mélange
# C'est ici que la puissance du modèle apparaît : on "construit" nos molécules.
# Ethanol : contient 1 CH3, 1 CH2 et 1 OH
ethanol = MoleculeUNIFAC('Ethanol', {'CH3': 1, 'CH2': 1, 'OH': 1})
# Eau : est considérée comme un groupe unique H2O
eau = MoleculeUNIFAC('Eau', {'H2O': 1})
# Acétone : contient 2 CH3 et un groupe carbonyle central
acetone = MoleculeUNIFAC('Acetone', {'CH3': 2, 'CH3CO': 1})

# ÉTAPE 6 : Simulation et Affichage
print("Paramètres moléculaires UNIFAC (Calculés par somme de groupes) :")
print("="*65)
print(ethanol)
print(eau)
print(acetone)
print()

# Calcul pour le système Ethanol(1) - Eau(2)
x1_range = np.linspace(0.01, 0.99, 99)
ln_g1_c, ln_g2_c = unifac_combinatorial(x1_range, ethanol, eau)

gamma1_comb = np.exp(ln_g1_c)
gamma2_comb = np.exp(ln_g2_c)

print("Contribution combinatoire UNIFAC - Ethanol(1) / Eau(2) :")
print("="*65)
print(f"{'x_ethanol':<12} {'gamma1_comb':<15} {'gamma2_comb':<15}")
print("-"*65)
for i in [0, 24, 49, 74, 98]:
    print(f"{x1_range[i]:<12.3f} {gamma1_comb[i]:<15.4f} {gamma2_comb[i]:<15.4f}")

# ÉTAPE 7 : Graphique de la contribution de forme
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_comb, 'b-', linewidth=2, label='Gamma1 (Ethanol) - comb.')
plt.plot(x1_range, gamma2_comb, 'r-', linewidth=2, label='Gamma2 (Eau) - comb.')
plt.axhline(y=1, color='k', linestyle='--', alpha=0.3)
plt.xlabel('Fraction molaire éthanol, x1', fontsize=12)
plt.ylabel('Coefficient d\'activité (partie comb.)', fontsize=12)
plt.title('UNIFAC - Contribution combinatoire Ethanol-Eau', fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0,1)
plt.tight_layout()
plt.savefig('unifac_combinatorial_ethanol_eau.png', dpi=300, bbox_inches='tight')   
plt.show()

# Note: La partie residuelle necessite les parametres d’interaction
# entre groupes qui sont stockes dans des tables UNIFAC extensives
print("\nNote: Le calcul complet UNIFAC necessite les parametres")
print("d’interaction entre groupes (disponibles dans DECHEMA)")