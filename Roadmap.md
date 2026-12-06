# Roadmap — Projet 5 : Exécution optimale

> Impact, risque, couverture croisée et manipulation de prix.
> Sujet : `LRR_projets_validation.pdf`, pp. 13–14. Cours : `Course/` (L6, L7, L9, TP8).

---

## 0. Cadre

**Le projet se fait entièrement en simulation.** Le sujet fixe le modèle (Almgren–Chriss généralisé) et tous les paramètres. Les tâches T1 à T4 n'utilisent aucune donnée de marché. Les données disponibles servent seulement à donner un ordre de grandeur réaliste aux paramètres (voir l'étape 6). Ce n'est pas noté directement, donc au plus ½ page en annexe.

### Barème, et ce qu'il impose

| Critère | Pts | Conséquence |
|---|---|---|
| Validation T1 | 4 | **Bloquant** : si T1 échoue, le reste n'est pas noté. C'est la priorité absolue. |
| Qualité numérique | 5 | Au moins 5 graines, moyenne ± écart-type, IC à 95 % pour le Monte-Carlo, courbes de convergence, temps de calcul. |
| Analyse économique D1 à D4 | 7 | Chaque réponse s'appuie sur une figure ou un tableau précis. Une figure sans interprétation ne rapporte rien. |
| Clarté, échecs | 4 | Rapport de 8 pages au maximum. Tenir un journal des échecs dès le départ. |

### Livrables

- Un rapport de 8 pages au maximum, figures comprises.
- Un code Python (PyTorch) qui s'exécute du début à la fin avec des graines fixées et qui reproduit toutes les figures et tous les tableaux.

### Cours mobilisés

- **L6** : dérivation de la HJB, Almgren–Chriss (exemple E2), modèle LQ / Riccati, théorème de vérification.
- **L7** : les trois astuces PINN (condition terminale imposée dans le réseau, échantillonnage le long d'une politique pilote, Hamiltonien explicite) et le deep hedging (normalisation des entrées, fuite d'information).
- **TP8** : squelette de code PINN et autodiff (`create_graph=True`), points de contrôle de validation.
- **L9** (optionnel) : actor-critic en temps continu, utilisable comme 3ᵉ solveur pour T3.

### Modèle (rappel)

- Inventaire q_t ∈ ℝᵈ, vitesse v_t, dq_t = v_t dt, objectif q_T = 0.
- Prix : dS_t = Γ v_t dt + L dW_t, avec Σ = LLᵀ.
- Prix d'exécution : S_t + η v_t, avec η diagonale positive.
- Critère à maximiser : J(v) = E[ ∫₀ᵀ ( qᵀΓv − Σᵢ ηᵢ|vᵢ|^{1+φ} − (γ/2) qᵀΣq ) dt − A|q_T|² ].
- Valeurs par défaut : T = 1, σᵢ = 1, ηᵢ = 0.1, φ = 1, Γ = 0.

---

## Étape 1 — Infrastructure (½ jour)

Arborescence dans `src/optimal_exec/` :

- [x] `config.py` : paramètres et graines, presets `t1_params` … `t4_params`.
- [x] `closed_form.py` : toutes les solutions de référence (T1 à A fini et infini, T2, cercle de T4).
- [x] `model.py` : récompenses, Hamiltonien explicite, feedback et simulateur (Euler, OU exact), communs aux deux solveurs.
- [x] `nets.py` : MLP tanh.
- [x] `pinn.py` : solveur PINN sur la HJB, générique en dimension d et en φ (étape 2).
- [x] `policy.py` : entraînement du réseau de politique (étape 2).
- [x] `experiments/references.py` ; `experiments/t1.py … t4.py` à ajouter au fil des étapes.
- [x] `make_all.py` : régénère toutes les figures et tous les tableaux.
- [x] `tests/` : 37 tests (formules fermées, Riccati, Hamiltonien, résidu HJB, simulateur).

Points techniques :

- [x] Dépendances : `torch`, `numpy`, `scipy`, `matplotlib`.
- [x] Calculs en `float64` pour les résidus d'EDP.
- [x] Un utilitaire `run_seeds(f, seeds=range(5))` qui renvoie moyenne et écart-type.
- [x] Un chronomètre pour mesurer le temps de calcul de chaque solveur.
- [x] Un fichier `FAILURES.md` (journal des échecs) pour alimenter la section « Échecs » du rapport.

---

## Étape 2 — T1 : validation en d = 1 (3 à 4 jours, le plus important)

### 2.1 Écrire la HJB

Avec Γ = 0 et V(t,q) la fonction valeur :

```
∂ₜV + sup_v [ v ∂_qV − η|v|^{1+φ} ] − ½ γ σ² q² = 0,   V(T,q) = −A q²
```

- Pour φ = 1, le sup vaut (∂_qV)²/(4η), atteint en v* = ∂_qV/(2η).
- Remplacer le sup par cette formule explicite (astuce 3 de L7) plutôt que de l'optimiser numériquement.
- S n'apparaît pas dans J quand Γ = 0, donc l'état se réduit à (t, q). L'équation est d'ordre 1, sans terme de diffusion.

### 2.2 Référence exacte à A fini

C'est ce qui permet de montrer la convergence quand A → ∞.

- Avec l'ansatz V = −h(t) q², on obtient la Riccati h′ = h²/η − γσ²/2, avec h(T) = A.
- Solution : h(t) = ηk · coth(k(T−t) + c), où coth(c) = A/(ηk) et k = √(γσ²/2η).
- Le contrôle optimal est v = −h q / η.
- Quand A → ∞, c → 0 et on retrouve q*_t = q₀ sinh(k(T−t)) / sinh(kT).

- [x] Implémenter la référence à A fini et à A = ∞, plus l'optimum exact du problème discrétisé (`lq_discrete`).
- [x] Tracer ‖q^A − q^∞‖ en fonction de A ∈ {1, 10, 10², 10³, 10⁴} : l'écart décroît en O(1/A).

### 2.3 Solveur PINN

- [x] Condition terminale imposée exactement. L'ansatz naïf V_θ = −A q² + (T−t) Φ_θ échoue (couche limite, voir FAILURES.md) ; on utilise V_θ = g + (T−t)Φ_θ avec g = valeur exacte du problème d'impact pur, ce qui permet A = ∞.
- [x] Points de collocation : mélange d'une boîte uniforme et d'un pilote TWAP bruité (astuce 2 de L7).
- [x] Activation tanh, entrées normalisées.
- [x] Grand A ⇒ problème raide : résidu normalisé par 1 + |∂ₜV| + |H|. Noté comme difficulté rencontrée.
- [x] Extraire la politique v = ∂_qV_θ / (2η) et l'intégrer par RK4 (l'erreur d'Euler masquait celle du PINN).

### 2.4 Réseau de politique

- [x] v_θ(t/T, q) = pilote −Aq/(η + A(T−t)) + correction, schéma d'Euler avec N pas.
- [x] Maximiser J par simulation (une trajectoire suffit : le cas d = 1 est déterministe).
- [x] Étudier la convergence en N : erreur de discrétisation (exacte, via `lq_discrete`) et écart d'optimisation séparés.

### 2.5 Livrables T1

- [x] Pour kT ∈ {0.5, 2, 5}, soit γ ∈ {0.05, 0.8, 5} : q*(t) exact, PINN et politique sur une même figure (`t1_inventory`).
- [x] Tableau : erreur L∞ sur q, erreur relative sur V(0, q₀) et sur J, avec ± sur 5 graines, plus le temps de calcul (`t1_main`).
- [x] Figure de convergence en A (`t1_convergence_A`), plus convergence en N (`t1_convergence_N`), courbes d'entraînement (`t1_training`) et ablation (`t1_ablation`).

---

## Étape 3 — T2 : couverture croisée, d = 2 (2 jours)

Paramètres : q₀ = (1, 0), γ = 0.8, η₁ = 0.1, η₂ = 0.01, ρ ∈ {0, 0.5, 0.9}.

### 3.1 (a) Formule fermée

- Riccati matricielle avec V = −qᵀH(t)q : H′ = H η⁻¹ H − ½ γ Σ, avec H(T) = A·I.
- Quand A → ∞, la trajectoire vérifie q̈ = ½ γ η⁻¹ Σ q, une EDO linéaire.
- On diagonalise η^{-1/2} Σ η^{-1/2}. Chaque mode j suit sinh(k_j(T−t)) / sinh(k_j T).

- [x] Implémenter la formule fermée (A = ∞) et la Riccati intégrée par `scipy` (A fini).
- [x] Faire tourner le PINN et la politique de T1 en d = 2 (PINN : 2·10⁴ itérations, l'amplification par 1/η₂ l'impose, voir FAILURES.md).
- [x] Comparer les trois sur q₁(t) et q₂(t) (`t2_inventory`, `t2_main`).

### 3.2 (b) Gain dû à l'actif 2

- [x] Gain = J_{d=2} − J_{actif 1 seul}, en valeur absolue et en %, pour chaque ρ (`t2_gain` ; référence de même discrétisation que le solveur).
- [x] Contrôle de cohérence : le gain doit valoir 0 pour ρ = 0.

### 3.3 Matière pour D2

- [x] Tracer q₂(t) et le ratio de couverture q₂/q₁ contre −ρ (`t2_hedge_ratio`).
- [x] Cartes du gain en fonction de (ρ, η₂) et de (ρ, γ) (`t2_gain_map`, `t2_gain_grid`).

---

## Étape 4 — T3 : liquidité stochastique, sans formule fermée (3 jours)

Paramètres : d = 1, φ = 0.5, γ = 0.8, η_t = η̄ e^{Y_t}, dY_t = −βY_t dt + ν dB_t, η̄ = 0.1, β = 2, ν = 1.

### 4.1 Modèle

- État (t, q, Y).
- Hamiltonien explicite : sup_v [ p v − η|v|^{3/2} ] = (4/27) · |p|³ / η².
- La HJB est maintenant d'ordre 2 en y, avec les termes −βy ∂_yV + ½ν² ∂²_yV. C'est le vrai test du PINN.

### 4.2 Méthode

- [x] **PINN** sur la HJB en (t, q, y), A = ∞, ansatz pilote −η̄e^y\|q\|^{3/2}/√(T−t), CPU float64.
- [x] **Politique adaptative** : v_θ(t, q, Y), 4096 trajectoires par itération, GPU float32.
- [x] **Meilleur calendrier déterministe** : calculé exactement (E[e^{Y_t}] connu, L-BFGS, sans Monte-Carlo) — `deterministic.py`.
- [x] Nombres aléatoires communs pour toutes les comparaisons (IC de la différence appariée).
- [ ] (Optionnel) actor-critic de L9 comme 3ᵉ solveur.

### 4.3 Validations faute de formule fermée

- [x] ν = 0 et Y ≡ 0 doivent redonner une solution déterministe (contrôle de cohérence).
- [x] Le PINN et la politique doivent concorder (2.06 % contre 1.97 %, écart significatif non expliqué).
- [ ] J doit converger en N et avec le nombre de trajectoires (non fait : pourrait expliquer l'écart PINN/politique).

### 4.4 Matière pour D3

- [x] Tracer la vitesse v en fonction de Y à (t, q) fixés (`t3_speed_vs_liquidity`).
- [x] Valeur de l'adaptativité = (J_adapt − J_det) / |coût_det|, avec un IC à 95 % (`t3_main`), et en fonction de ν (`t3_value_vs_nu`).

---

## Étape 5 — T4 : impact croisé et manipulation (2 jours)

Paramètres : d = 2, q₀ = 0, γ = 0.01, |qᵢ| ≤ 1, Γ = (1 2 ; 0 1).

### 5.1 Calcul à faire avant de coder

- Le gain d'impact vaut ∫ qᵀ Γ dq.
- Si Γ est symétrique, c'est une différentielle exacte, d(½ qᵀΓq). Elle est nulle sur un aller-retour qui part de 0 et y revient : c'est la réponse à T4(b).
- La partie antisymétrique de Γ donne 2 × l'aire orientée de la boucle.
- Benchmark du cercle q_t = ½(cos 2πt − 1, ± sin 2πt) :
  - gain d'impact π/2 ≈ 1.571 ;
  - coût temporaire 0.1 · π² ≈ 0.987 ;
  - pénalité de risque ≈ 0.003 ;
  - total J ≈ 0.58 ✓.

### 5.2 Implémentation

- [x] Contrainte |qᵢ| ≤ 1 : politique projetée sur la boîte, et référence L-BFGS-B avec bornes exactes. Le PINN utilise une pénalité κ = 100.
- [x] Montrer J ≥ 0.58 ; tracer la boucle apprise et son sens de parcours.
- [x] (b) Avec Γ symétrique, montrer que J → 0⁻.

### 5.3 Matière pour D4

- [x] Sans la contrainte, J est homogène de degré 2 en l'amplitude de la boucle (pour φ = 1, tous les termes sont quadratiques). Le profit est donc non borné : tracer J en fonction de la borne de position.
- [x] Énoncer la condition d'absence d'arbitrage dynamique (Huberman–Stanzl, Gatheral) : l'impact permanent est linéaire et Γ est symétrique (semi-définie positive en dimension d). La relier au résultat.

---

## Étape 6 — Données réelles (optionnel, 1 à 2 jours au plus, ½ page d'annexe)

| Usage | Données | Ce qu'on en tire |
|---|---|---|
| D1 : ordre de grandeur de kT | `mbp-1` MSFT ou `tbbo` GME | σ intraday ; η via le spread et la profondeur, ou via la régression du coût d'exécution sur la vitesse. Puis kT réaliste pour un ordre de x % de l'ADV. |
| D2 : couverture croisée réaliste | `ohlcv-1m` sur une paire de futures CME (ES/NQ, ZN/ZF) | ρ empirique (souvent supérieur à 0.9) et rapport de liquidité η₁/η₂ |
| T3 : paramètres de Y | `mbp-10` / `book-10` | log(spread) ou −log(profondeur) comme proxy de Y ; ajustement OU de β et ν |
| φ (exposant d'impact) | `mbo` / `tbbo` | Régression log-log de l'impact sur la taille, à comparer avec φ ≈ 0.5 (loi en racine carrée) |

Les données daily (Compustat), Fama-French et OSAP ne servent à rien ici, sauf l'ADV et la vol daily pour mettre à l'échelle.

---

## Étape 7 — Rapport (2 jours, à réserver)

Structure suggérée, 8 pages :

| Section | Longueur |
|---|---|
| Modèle et HJB | ½ page |
| Méthodes, avec les choix de ν, ν_T et w | 1 page |
| T1 + D1 | 1,5 page |
| T2 + D2 | 1,5 page |
| T3 + D3 | 1,5 page |
| T4 + D4 | 1 page |
| Échecs et limites | ½ page |
| Annexe données | ½ page |

Pistes pour D1 :
- k = √(γσ²/2η) mesure l'arbitrage entre l'aversion au risque d'inventaire et le coût d'impact temporaire.
- kT ≫ 1 veut dire une liquidation très rapide en début de période (front-loading) : le trader paie l'impact pour se débarrasser du risque.

Contrôle final :

- [ ] `uv run python -m optimal_exec.make_all` régénère toutes les figures et tous les tableaux depuis un dépôt propre.
- [ ] Chaque nombre du rapport est donné en moyenne ± écart-type sur au moins 5 graines.
- [ ] Chaque estimation Monte-Carlo a son IC à 95 %.
- [ ] Chaque question D renvoie à une figure ou un tableau numéroté.

---

## Priorités si le temps manque

T1 > T4 (analytique et rapide) > T2 > T3 > données réelles.

## Références

- R. Almgren, N. Chriss (2001). Optimal execution of portfolio transactions. *Journal of Risk* 3(2), 5–39.
- G. Huberman, W. Stanzl (2004). Price manipulation and quasi-arbitrage. *Econometrica* 72(4), 1247–1275.
- J. Gatheral (2010). No-dynamic-arbitrage and market impact. *Quantitative Finance* 10(7), 749–759.
- R. Almgren (2012). Optimal trading with stochastic liquidity and volatility. *SIAM J. Financial Math.* 3(1), 163–181.
- M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707.
- H. Buehler, L. Gonon, J. Teichmann, B. Wood (2019). Deep hedging. *Quantitative Finance* 19(8), 1271–1291.
