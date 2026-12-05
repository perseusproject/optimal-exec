# Journal des échecs

Alimente la section « Échecs et limites » du rapport (critère Clarté, 4 pts).
Pour chaque entrée : date, tâche, ce qui a été tenté, symptôme, cause identifiée, ce qui a été fait.

| Date | Tâche | Tentative | Symptôme | Cause | Suite donnée |
|---|---|---|---|---|---|
| 2026-12-05 | Infra | `optimal_speed` pour φ > 1 | Gradient NaN en p = 0 | v* ∝ \|p\|^{1/φ} a une pente infinie en 0 | Sans objet pour le projet (φ ∈ {1, 0.5}) ; documenté dans `model.py` |
| 2026-12-05 | T1 | PINN avec l'ansatz naïf V = −A q² + (T−t)Φ_θ (A = 10, 100, 1000 ; kT = 2) | V(0,q₀) faux de −40 % à A = 10 ; résidu non normalisé jusqu'à 10¹³ ; NaN à A = 1000 | Couche limite de largeur η/A en t = T : h(t) passe de A à ≈ ηk, Φ_θ doit reproduire (A−h)/(T−t), qui varie de 10 à 1000 ; la limite A → ∞ est singulière | Ansatz « pilote » : g = valeur exacte du problème d'impact pur (γ = 0), le réseau n'apprend que la correction lisse due au risque. A = ∞ devient possible. Ablation dans `t1_ablation` |
| 2026-12-05 | T1 | Réseau de politique sans pilote, A = 1000 | Écart d'optimisation de 3,5 % (kT = 5), contre 0,06 % à A = 10 | Même couche limite : la vitesse optimale saute à ≈ −q/(η/A + T − t) près de T | Politique = pilote −Aq/(η + A(T−t)) + correction ; le pilote est l'optimum exact du problème discret quand γ = 0. Écart ≈ 10⁻⁴ |
| 2026-12-05 | T1 | Évaluation de la politique du PINN par Euler (N = 4000) | Plancher d'erreur sup\|q − q*\| ≈ 4·10⁻³ à kT = 5, indépendant de l'entraînement | Erreur O(h k²) du schéma d'évaluation, pas du PINN | Évaluation par RK4 (`integrate_deterministic`) |
| 2026-12-05 | T1 | RK4 avec A = ∞ | J ≈ −1.7·10⁸ | Le dernier étage évalue la politique en t ≈ T où v ≈ −q/(T−t) est singulière | Dernier pas en point milieu (jamais d'évaluation en t = T) ; test ajouté |
| 2026-12-05 | T2 | PINN avec le budget de T1 (10⁴ itérations), η₂ = 0.01 | sup\|q₂ − q₂*\| ≈ 1–2·10⁻², dix fois plus qu'en T1 ; à ρ = 0, position parasite \|q₂\| ≈ 0.02 alors que q₂* ≡ 0 | v₂ = ∂_{q₂}V/(2η₂) : l'erreur sur le gradient est amplifiée par 1/η₂ = 100 (×10 par rapport à l'actif 1) | Testé : batch 4096, largeur 128, lr plus faible, sans normalisation (pas mieux). Retenu : 2·10⁴ itérations + bruit pilote 0.3 → 2–6·10⁻³ sur q₂, 10⁻⁵ sur J |
| 2026-12-05 | T3 | Normalisation des entrées y/y_scale avec y_scale = ν/√(2β) | NaN partout pour ν = 0 (cas de contrôle) | Division 0/0 | y_scale = 1 quand ν = 0 ; test ajouté |
| 2026-12-05 | T3 | Conversion directe GPU (MPS, float32) → CPU float64 en un seul `.to()` | Crash « Undefined type Double » après 4 min d'entraînement | Le GPU Apple ne supporte pas le float64 : la conversion de type s'exécutait sur le GPU | Passer d'abord sur CPU, puis en float64 ; test ajouté |
| 2026-12-05 | T3 | PINN, ν = 0 (liquidité constante) | V(0,q₀,0) surestimée d'≈ 0,3 % alors que la politique déduite est optimale (écart < 0,1 %) | La valeur est moins bien apprise que son gradient en q (seul le gradient fixe la politique) | Rapporter les deux ; la valeur de l'adaptativité est mesurée par Monte-Carlo apparié, pas par V₀ |
