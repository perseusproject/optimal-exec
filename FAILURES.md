# Journal des échecs

Alimente la section « Échecs et limites » du rapport (critère Clarté, 4 pts).
Pour chaque entrée : date, tâche, ce qui a été tenté, symptôme, cause identifiée, ce qui a été fait.

| Date | Tâche | Tentative | Symptôme | Cause | Suite donnée |
|---|---|---|---|---|---|
| 2026-12-05 | Infra | `optimal_speed` pour φ > 1 | Gradient NaN en p = 0 | v* ∝ \|p\|^{1/φ} a une pente infinie en 0 | Sans objet pour le projet (φ ∈ {1, 0.5}) ; documenté dans `model.py` |
| 2026-12-05 | T1 | PINN avec l'ansatz naïf V = −A q² + (T−t)Φ_θ (A = 10, 100, 1000 ; kT = 2) | V(0,q₀) faux de −40 % à A = 10 ; résidu non normalisé jusqu'à 10¹³ ; NaN à A = 1000 | **Vérifiée le 06/12 (E2)** : le point de départ g = −A q² est faux d'un facteur Aτ/η partout hors de la couche limite ; le résidu normalisé sature à 1 (gradient nul) et le réseau reste à V ≈ −A q². Le sous-échantillonnage près de T est disculpé | Ansatz « pilote » : g = valeur exacte du problème d'impact pur (γ = 0), le réseau n'apprend que la correction lisse due au risque. A = ∞ devient possible. Ablation dans `t1_ablation` |
| 2026-12-05 | T1 | Réseau de politique sans pilote, A = 1000 | Écart d'optimisation de 3.5 % (kT = 5), contre 0.06 % à A = 10 | **Réfutée le 06/12 (E3)** : pas de couche limite à N = 200 (h ≫ η/A). Instabilité de l'optimiseur : la pénalité terminale rend le problème raide (∝ A) et lr = 5·10⁻³ dépasse le seuil de stabilité ; avec lr = 10⁻³, écart 0.29 % | Politique = pilote −Aq/(η + A(T−t)) + correction ; le pilote est l'optimum exact du problème discret quand γ = 0. Écart ≈ 10⁻⁴ |
| 2026-12-05 | T1 | Évaluation de la politique du PINN par Euler (N = 4000) | Plancher d'erreur sup\|q − q*\| ≈ 4·10⁻³ à kT = 5, indépendant de l'entraînement | Erreur O(h k²) du schéma d'évaluation, pas du PINN | Évaluation par RK4 (`integrate_deterministic`) |
| 2026-12-05 | T1 | RK4 avec A = ∞ | J ≈ −1.7·10⁸ | Le dernier étage évalue la politique en t ≈ T où v ≈ −q/(T−t) est singulière | Dernier pas en point milieu (jamais d'évaluation en t = T) ; test ajouté |
| 2026-12-05 | T2 | PINN avec le budget de T1 (10⁴ itérations), η₂ = 0.01 | sup\|q₂ − q₂*\| ≈ 1–2·10⁻², dix fois plus qu'en T1 ; à ρ = 0, position parasite \|q₂\| ≈ 0.02 alors que q₂* ≡ 0 | **Vérifiée le 06/12 (E6)**, deux coupables : (1) à ρ = 0.9 la couverture : q₂* descend à −0.44, hors du domaine échantillonné (boîte ≥ −0.25, bruit 0.1 autour de 0) ; (2) l'amplification par 1/η₂, confirmée (erreur ∝ η₂^−0.8) | Testé : batch 4096, largeur 128, lr plus faible, sans normalisation (pas mieux). Retenu : 2·10⁴ itérations + bruit pilote 0.3 → 2–6·10⁻³ sur q₂, 10⁻⁵ sur J |
| 2026-12-05 | T3 | Normalisation des entrées y/y_scale avec y_scale = ν/√(2β) | NaN partout pour ν = 0 (cas de contrôle) | Division 0/0 | y_scale = 1 quand ν = 0 ; test ajouté |
| 2026-12-05 | T3 | Conversion directe GPU (MPS, float32) → CPU float64 en un seul `.to()` | Crash « Undefined type Double » après 4 min d'entraînement | Le GPU Apple ne supporte pas le float64 : la conversion de type s'exécutait sur le GPU | Passer d'abord sur CPU, puis en float64 ; test ajouté |
| 2026-12-05 | T3 | PINN, ν = 0 (liquidité constante) | V(0,q₀,0) surestimée d'≈ 0.3 % alors que la politique déduite est optimale (écart < 0.1 %) | **Révisée le 06/12 (E9)** : à ν = 0, pas de biais significatif (±0.36 %). Erreur sur V₀ au premier ordre, erreur sur J au second (théorème de l'enveloppe) | Rapporter les deux ; la valeur de l'adaptativité est mesurée par Monte-Carlo apparié, pas par V₀ |
| 2026-12-05 | T4 | Réseau de politique entraîné depuis q₀ = 0 seul (comme en T1–T2) | Reste bloqué sur « ne rien faire » (J ≈ 10⁻⁸, \|q\| ≈ 10⁻³) pour toutes les graines ; sans pilote aussi | **Révisée le 06/12 (E10)** : symétrie du problème en q₀ = 0 (4 boucles optimales équivalentes, J sans terme du premier ordre). Le pilote est disculpé (bloqué aussi sans pilote ; débloqué avec pilote si lr = 10⁻³ ou A = 10), de même que l'ε d'Adam ; q₀ = (0.01 ; 0) suffit | Entraînement depuis des positions initiales dispersées dans la boîte (64 trajectoires, 2/3 des itérations), puis affinage depuis q₀ = 0 : 99.7 % de l'optimum de référence. Ablation `policy_no_spread` dans `t4_main` |
| 2026-12-05 | T4 | PINN sur la HJB sans contrainte | Problème mal posé : V = +∞ (profit non borné) | La contrainte d'état \|qᵢ\| ≤ 1 n'entre pas dans une HJB intérieure. **Variabilité expliquée le 06/12 (E11)** : domaine d'échantillonnage et coin de V en 0 | Pénalité −κΣ(\|qᵢ\|−1)₊² ; κ = 10 : déborde de la boîte (77 % de l'optimum) ; κ = 300–1000 : problème raide, échec (J < 0) ; κ = 100 : 86–95 % selon la graine |
| 2026-12-05 | T4 | Gain d'impact croisé évalué au point gauche | Pour Γ symétrique, un aller-retour discret coûte −½h Σ vᵀΓv h ≠ 0 (faux coût en O(h)) | qᵢᵀΓ(q_{i+1} − qᵢ) n'est pas une différence exacte | Gain évalué au point milieu : Σ q_midᵀΓΔq est télescopique pour Γ symétrique ; test ajouté. Sans effet sur T1–T3 (Γ = 0) |

## Enquête du 2026-12-06 : causes vérifiées

Chaque explication du tableau était une hypothèse. Pour chaque échec, on a listé les suspects, puis lancé un test qui les départage : on change un seul ingrédient à la fois, sur 2 à 5 graines.
Scripts : `diagnostics/root_causes.py` (T1–T4) et `diagnostics/root_causes_t4.py` (2ᵉ tour T4). Sorties : `results/diagnostics/`.
Les numéros E1–E12 suivent l'ordre du tableau.

**E1, E4, E5, E7, E8, E12 : causes prouvées, pas de test supplémentaire.** Chacune est démontrée par le calcul ou par une intervention qui supprime le symptôme :
- E1 : produit inf·0 dans le gradient de |p|^{1/φ} ;
- E4 : RK4 à la place d'Euler supprime le plancher ;
- E5 : la politique est singulière en t = T ;
- E7 : division 0/0 ;
- E8 : le GPU Apple n'a pas de float64 ;
- E12 : identité Σ qᵢᵀΓΔqᵢ = ½q_NᵀΓq_N − ½Σ ΔqᵀΓΔq pour Γ symétrique (test unitaire).

**E2, PINN avec l'ansatz naïf (T1, kT = 2, 2 graines).**
- Suspects : couche limite mal résolue (échantillonnage) ; normalisation ; capacité ; point de départ g = −Aq².
- Tests : A ∈ {1, 10, 100} ; à A = 100, temps échantillonnés en log-uniforme près de T, et résidu non normalisé.

| A, variante | erreur sur q | V(0) / V* − 1 | perte finale |
|---|---|---|---|
| 1 | 0.008 | −3·10⁻⁴ | 7·10⁻⁵ |
| 10 | 0.27 | −0.77 | 0.095 |
| 100 | 0.37 | +54 | 0.35 |
| 100, τ log-uniforme | 0.50 | +120 | 0.73 |
| 100, sans normalisation | 0.81 | +105 | 1.3·10⁸ |

- À A = 100, l'erreur relative sur V vaut exactement Aτ/η (0.1 ; 1 ; 10 ; 91 pour τ = 10⁻⁴ … 0.1). Le réseau n'a rien appris : V_θ ≈ −Aq² partout.
- Mécanisme : H = A²q²/η est énorme, donc le résidu normalisé H/(1 + H) sature à 1 et son gradient s'annule. Sans normalisation, la perte vaut 10⁸.
- **Coupable : le point de départ −Aq², faux d'un facteur Aτ/η partout hors de la couche limite.** Échantillonnage disculpé (pire quand on concentre les points près de T).
- L'ansatz pilote corrige exactement ce point de départ.

**E3, politique sans pilote (T1, kT = 2, N = 200, 2 graines).**
- Suspects : couche limite ; taux d'apprentissage.

| A | écart à l'optimum discret, lr = 5·10⁻³ | lr = 10⁻³ |
|---|---|---|
| 10 | 0.07 % | 0.16 % |
| 100 | 0.24 % | 0.19 % |
| 1000 | **12.7 %** | 0.29 % |

- À A = 1000 et lr = 5·10⁻³, J oscille (sauts relatifs 3·10⁻⁴ contre 2·10⁻⁹ à lr = 10⁻³), et l'erreur sur la vitesse est partout, pas seulement à la fin (0.99).
- À N = 200 il n'y a pas de couche limite : h = 5·10⁻³ ≫ η/A = 10⁻⁴, et la vitesse optimale au dernier pas (−0.55) n'a pas de saut.
- **Coupable : instabilité de l'optimiseur.** La pénalité terminale crée une direction raide (∝ A) dans l'espace des paramètres. Le pilote la supprime (q_T ≈ 0 automatiquement) : c'est un préconditionneur.
- Il reste un écart de 0.2–0.3 % sans pilote quel que soit A (capacité et budget), contre 10⁻⁵ avec.

**E6, erreur sur q₂ (T2, 2 graines, sup|q₂ − q₂*|).**
- Suspects : amplification par 1/η₂ ; couverture du domaine d'échantillonnage ; budget d'itérations.

| configuration | ρ = 0.9 | ρ = 0 |
|---|---|---|
| budget T1 (10⁴ it., boîte (−0.25 ; 1.25), bruit 0.1) | 0.083 | 0.040 |
| + boîte (−0.75 ; 1.25) | 0.011 | 0.017 |
| + bruit pilote 0.3 | 0.011 | 0.012 |
| + 2·10⁴ itérations | 0.033 | 0.013 |
| configuration finale (les trois) | 0.0016 | 0.0055 |

- À ρ = 0.9, q₂* descend à −0.44 (t ≈ 0.28) : le chemin optimal sort du domaine échantillonné. Élargir la boîte *ou* le bruit divise l'erreur par 7.5 ; doubler les itérations, par 2.5 seulement.
- Amplification (ρ = 0, budget T1) : erreur 0.0062 ; 0.0164 ; 0.040 pour η₂ = 0.1 ; 0.03 ; 0.01, soit ∝ η₂^−0.8.
- **Coupables : la couverture (principal à ρ = 0.9) et l'amplification par 1/η₂ (plancher, visible à ρ = 0).**

**E9, valeur V₀ du PINN en T3 (5 graines ν = 1, 3 graines ν = 0).**
- Suspects : erreur du PINN ; erreur d'Euler de l'évaluation (N = 1000) ; erreur Monte-Carlo.
- Méthode : J_adapt(N) = J_det(N) exact + différence appariée, pour N ∈ {100, 300, 1000, 3000}, extrapolé en N → ∞ (Richardson).

Le +0.29 % rapporté se décompose ainsi :
- **+0.20 % ± 0.10** : erreur propre du PINN. V₀ est *inférieure* à la vraie valeur de sa politique (5 graines sur 5) : c'est un biais **pessimiste**, pas optimiste comme écrit ;
- **−0.11 %** : Euler à N = 1000 sous-estime J ;
- **+0.19 %** : erreur Monte-Carlo **commune à toutes les graines**, car les mêmes trajectoires (EVAL_SEED) servent pour toutes. Sur les 2¹⁶ trajectoires de l'évaluation d'origine, la moyenne MC de J_det dépasse sa valeur exacte de 0.185 % (3 erreurs-types). L'écart-type entre graines ne la voit pas.
- Recoupement : corrigé de ces deux effets, le run d'origine redonne V₀ = −0.18610, exactement la valeur du nouveau run. L'entraînement est donc reproductible.
- À ν = 0, V₀ − J* = +0.15 % ± 0.36 : non significatif.
- Pourquoi J est bien plus juste que V₀ : J est stationnaire en la politique (théorème de l'enveloppe), donc une erreur ε sur V coûte O(ε²) sur J. À ν = 0 : 0.003 % sur J contre 0.36 % sur V₀.
- Les gains d'adaptativité ne sont pas touchés : ce sont des différences appariées.

**E9 bis, écart PINN/politique en T3 (2.06 % contre 1.97 %).**
- Le PINN évalué dans le cadre de la politique (A = 10³, N = 100, 2¹⁷ trajectoires) donne **1.98 %**, contre 1.97 % pour la politique.
- Valeur d'adaptativité du PINN en fonction de N : 2.00 % (100), 2.04 % (300), 2.05 % (1000), 2.06 % (3000).
- Décomposition de l'écart : grille N = 100 contre 1000 (0.05 point), A = 10³ contre ∞ (0.02), sous-optimalité de la politique (0.01).
- **Coupable : la grille de temps.** La politique est quasi optimale.

**E10, politique T4 bloquée en q ≡ 0 (2 graines par variante, 3000 itérations).**
- Fait de départ (vérifié) : le problème est invariant par rotation de 90° (η₁ = η₂, Σ = I, partie antisymétrique de Γ invariante par rotation, boîte carrée). Il y a donc **4 boucles optimales** de même valeur, à 3·10⁻⁷ près.
- V\*(0, εd) − V\*(0, 0) = 1.12 ε dans toutes les directions d : la valeur a un **cône** en 0. Pente prédite par le costate, 2η|v\*(0)| : à 0.1 % près.
- Avec q₀ = 0, J n'a pas de terme du premier ordre : « ne rien faire » est un point col.

| variante | J final |
|---|---|
| défaut : pilote, lr = 5·10⁻³, A = 10³ | 4·10⁻⁸ (bloqué) |
| sans pilote, lr 5·10⁻³ ou 10⁻³ | ≈ −10⁻⁵ (bloqué) |
| boucle ouverte v_θ(t), toutes variantes | ≈ −10⁻⁵ (bloqué) |
| ε d'Adam = 10⁻¹⁶ | bloqué |
| pilote + lr = 10⁻³ | 1.02 (sort vers 1000 it.) |
| pilote + A = 10 | 1.07 |
| **q₀ = (0.01 ; 0)** | **1.07 en 200 it.** |
| q₀ = (0.1 ; 0) | 1.14 en 50 it. |

- **Coupable : la symétrie du point de départ.** Il suffit de la briser de 1 % de la boîte pour que J ait un terme linéaire et que le gradient pointe vers la boucle.
- Sans brisure, la sortie du col est un effet du second ordre, que seuls certains réglages obtiennent.
- Disculpés : le pilote et l'ε d'Adam.

**E11, PINN T4 : J = 0.84 ± 0.16, et position parasite quand Γ est symétrique.**
- Suspects : coin de V en 0 ; pénalité et domaine d'échantillonnage ; budget.

| configuration | J (Γ non symétrique) | V_θ(0,0) | J depuis 0.3·d / J* | résidu \|q\| < 0.2 / intérieur | Γ symétrique : J ; V_θ(0,0) (exact 0) |
|---|---|---|---|---|---|
| q ∈ [−1.5 ; 1.5]², 2·10⁴ it. | 0.82–1.01 | 0.67–0.83 | 0.79–0.91 | 0.14 / 0.04 | −0.016 à −0.042 ; −0.43 à −0.51 |
| q ∈ [−1.5 ; 1.5]², 4·10⁴ it. | 0.88–0.97 | 0.83–0.90 | 0.79–0.92 | 0.14 / 0.03 | −0.04 à −0.06 ; −0.5 à −0.6 |
| q ∈ [−1.1 ; 1.1]², 2·10⁴ it. | 1.01 ; 1.02 ; **0.11** | 1.07 ; 1.07 ; **2.5** | 0.98 ; 0.98 ; 0.10 | 0.03 / 0.01 | −0.000 ; −0.02 |

- (1) **Domaine d'échantillonnage.** Avec q ∈ [−1.5 ; 1.5]², 56 % des points sont hors de la boîte, où la pénalité rend V très négatif (jusqu'à −25). Le réseau y consacre sa capacité : V est faux de 20–35 % en 0, et la politique atteint 80–90 % de J* même loin de 0.
  - En réduisant à [−1.1 ; 1.1]² : perte ÷ 15, V(0,0) juste à 1 %, 98 % de J*, et Γ symétrique devient exact.
  - Mais une graine sur 3 converge vers une fausse solution (V = 2.5 > J*). Sur un domaine tronqué, la contrainte d'état n'impose plus de condition au bord, et l'HJB a d'autres solutions.
  - Dilemme : domaine large, problème bien posé mais mal appris ; domaine serré, bien appris mais mal posé.
- (2) **Coin en 0** (cf. E10). Le résidu est 2 à 3 fois plus grand pour |q| < 0.2 qu'ailleurs dans la boîte ; avec Γ symétrique, où V est lisse, il ne l'est pas.
  - Vitesse de départ |v_θ(0,0)| de 1.5 à 6.1 selon la graine, contre 5.6 exacte. Plus elle est faible, plus J est bas.
  - Partir de 0.02·d dans la meilleure direction fait passer la graine 4 de 0.58 à 0.91.
- Doubler les itérations change peu.
- **Coupables : le traitement de la contrainte d'état (principal), puis le coin de V en 0 (variabilité du départ).**

## 2026-12-07/08 : condition au bord de contrainte d'état (T4) et revue des correcteurs

**E11 résolu : la HJB posée sur la boîte, avec la condition de contrainte d'état sur ses faces.**
- Idée : sur une face |qᵢ| = 1, le trader ne peut pas sortir ; le sup du hamiltonien ne porte que sur les vitesses rentrantes (pᵢ ↦ min(pᵢ, 0) en qᵢ = +1, max(pᵢ, 0) en qᵢ = −1, `ExecModel.hjb_hamiltonian(state_constraint=True)`). Les points de collocation sont tirés dans la boîte, dont 20 % sur ses faces (10 % de ceux-ci sur un coin). Aucune information ne vient plus de l'extérieur de la boîte.
- Témoin (`face_condition=False`) : mêmes points, mais sup non contraint sur les faces.
- Script : `diagnostics/t4_state_constraint.py` (10 graines, une initialisation ; 48 points de départ : |q| = 0.3, |q| = 0.9, faces), puis `make_all t4` (tables `t4_pinn_constraint`, `t4_pinn_sensitivity`).

Chiffres officiels (`make_all t4`, table `t4_pinn_constraint` ; 10 graines, une initialisation ; solution fausse : |V_θ(0,0)/J* − 1| > 0.5 ; les colonnes suivantes portent sur les autres graines) :

| traitement | solutions fausses | J(0)/J* | V_θ(0,0)/J* − 1 | J/J* depuis \|q\| = 0.3 | résidu sur les faces | Γ symétrique : V_θ(0,0) |
|---|---|---|---|---|---|---|
| pénalité, [−1.5 ; 1.5]² | 2/10 | 0.82 ± 0.13 | −0.26 ± 0.07 | 0.84 ± 0.06 | 0.098 ± 0.010 | −0.38 ± 0.09 |
| pénalité, [−1.1 ; 1.1]² | 2/10 | 0.953 ± 0.008 | 0.008 ± 0.007 | 0.977 ± 0.003 | 0.05 ± 0.02 | – |
| boîte, sans condition | 0/10 | 0.91 ± 0.02 | 0.13 ± 0.04 | 0.944 ± 0.014 | 0.083 ± 0.012 | – |
| boîte + condition au bord | 1/10 | 0.966 ± 0.009 | −0.027 ± 0.005 | 0.9888 ± 0.0010 | 0.010 ± 0.007 | −0.005 ± 0.003 |
| boîte + condition, meilleure de 2 initialisations | 0/10 | 0.965 ± 0.009 | −0.026 ± 0.004 | 0.9889 ± 0.0009 | 0.0076 ± 0.0005 | −0.004 ± 0.004 |

(Le diagnostic `diagnostics/t4_state_constraint.py` utilisait un seuil de 0.25 sur |V_θ/J* − 1|, d'où 7/10 « fausses » pour la pénalité [−1.5 ; 1.5]² : cette pénalité donne surtout des valeurs fausses de 16 à 66 %, pas une autre solution.)

- La condition au bord améliore tout : V juste à 3 % au lieu de 26 % (pénalité) ou 13 % (témoin), 99 % de J* depuis |q| = 0.3, Γ symétrique exact à 4·10⁻³ près. Sans elle (témoin), V(0,0) est surestimée de 13 % : le réseau « sort » de la boîte sur ses faces (résidu sur les faces 8 fois plus grand).
- **Reste 1 : des solutions fausses, rares et détectables sans référence.** Sur 20 graines du réglage principal, l'initialisation 0 des graines 7, 18 et 19 converge vers V_θ(0,0) ≈ 2.3 J*, une autre solution de la HJB, avec une perte finale de 1.8 à 2.3·10⁻³ contre 3.3 à 4.4·10⁻⁴ pour les bonnes. Remède retenu : deux initialisations par graine, on garde la perte finale la plus faible (aucune référence utilisée) : 0/20 après sélection.
- **Échec de ce remède (5 % de points sur les faces).** La graine 0 a ses *deux* initialisations fausses (V_θ(0,0)/J* = 2.39 et 2.34 ; pertes 1.8 et 2.0·10⁻³) : la sélection ne peut rien, J/J* = 0.6 ± 0.8 sur 5 graines. Le signal sans référence reste la perte, 4 à 5 fois au-dessus de celle d'un bon entraînement ; il faudrait plus d'initialisations ou plus de points sur les faces (20 % : 0/20 après sélection ; 50 % : 0/10).
- **Reste 2 : boucle du PINN.** J/J* = 0.970 ± 0.005 (5 graines), 0.964 ± 0.010 (20 graines, pire 0.938). La boucle suit la référence sur sa première moitié puis revient par un cercle plus petit qui ne touche pas le coin (Hausdorff 0.20 ± 0.05 contre 0.026 pour la politique) ; départ lent en q = 0 (figure `t4_loop`).
- Sensibilité (5 graines, deux initialisations, table `t4_pinn_sensitivity`) : largeur, profondeur, lots et itérations donnent J/J* entre 0.94 et 0.97 ; largeur 32 : 3/10 entraînements faux, tous écartés.
- Figure `t4_loop` corrigée (2026-12-08) : les boucles du PINN étaient alignées sur la référence A = ∞, elle-même tournée de 90° par rapport à la référence A = 10³ tracée ; elles sont maintenant ramenées sur la référence tracée. Les métriques (Hausdorff, vitesse) n'étaient pas touchées.

**Revue des correcteurs (2026-12-07) : études ajoutées au pipeline** (toutes dans `make_all`, avec cache par job).
- T1 : erreurs sur la vitesse (globale et t ≥ 0.9) ; budget d'erreur sur le même problème discret (PINN à A = 10³ simulé sur la grille d'Euler N = 200) ; sensibilité aux hyperparamètres ; 20 graines à kT = 2 ; table D1 (coûts d'impact et de risque).
- T2 : domaine × itérations du PINN ; balayage de η₂ (conséquence pratique de l'amplification 1/η₂) ; points hors grille avec plusieurs paramètres modifiés, dont σ₂ ≠ σ₁ ; 20 graines à ρ = 0.9 ; contrainte de vente à découvert q₂ ≥ −c (référence exacte par L-BFGS-B, `deterministic.best_floored_schedule`, et réseau de politique avec projection, `ExecParams.q_min`).
- T3 : sensibilité à Y₀ ∈ {±1, ±0.5} (le PINN résout la HJB pour tout y : pas de réentraînement) ; balayage de β à ν fixé et à variance stationnaire fixée ; politique entraînée avec Y₀ aléatoire (`PolicyConfig.y0_spread`) contre politique entraînée en Y₀ = 0 ; écart des politiques au PINN par tranche de |y|/sd(Y_t) ; PINN évalué sur le problème de la politique.
- T4 : comparaison des traitements de la contrainte (pénalité, boîte, boîte + condition au bord) ; sensibilité du PINN ; métriques de forme et de vitesse des boucles (après rotation) ; seuil d'asymétrie ε* = 2πη/T (D4).
