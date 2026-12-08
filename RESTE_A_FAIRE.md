# Reste à faire (état au 2026-12-08 ; calculs relancés à 14 h 10)

## 1. Où en sont les calculs

Les calculs complets ont été arrêtés à 11 h 10. Aucun processus orphelin ne reste.
Chaque tâche terminée est en cache (`results/raw/full/<exp>/*.pkl`). Les 536 fichiers ont été relus sans erreur.
Une relance reprend là où le calcul s'est arrêté.

| Exp. | En cache | Reste | Durée estimée |
|---|---|---|---|
| T1 | 170 / 240 | 70 | ≈ 25 min sur 8 processus |
| T2 | 0 / 272 | 272 | ≈ 1–1.5 h sur 8 processus |
| T3 | politiques GPU 8 / 15, PINN 18 / 70 | 7 politiques (≈ 7 min chacune), 52 PINN | ≈ 1.5–2 h |
| T4 | complet | — | sorties finales déjà dans `results/` |

Relance, 13 processus au total plus le GPU, depuis la racine du dépôt :

```bash
uv run python -m optimal_exec.make_all t1 t2 --processes 8 > make_t1t2.log 2>&1 &
uv run python -m optimal_exec.make_all t3 --processes 5 > make_t3.log 2>&1 &
```

Tuer le parent ne tue pas les enfants : après tout arrêt, lancer `pgrep -fl "optimal_exec|multiprocessing"` et tuer ce qui reste.

## 2. ATTENTION : les tableaux T1–T3 de `results/tables/` sont provisoires

Ils ne doivent pas être lus comme des résultats :

- `t1_hyper.tex` et `t1_ablation.tex` viennent du calcul rapide (budget réduit) ;
- `t2_main.tex`, `t2_sens.tex`, `t3_compare.tex`, `t3_generalisation.tex` et `t3_value_vs_liquidity.tex` contiennent des données factices, écrites seulement pour que le rapport compile.

`make_all t1 t2` puis `make_all t3` les remplacent tous.
Le code de sortie a été modifié après le démarrage des calculs. Si le calcul tourne d'un bout à l'autre après la modification, rien de plus n'est à faire. Sinon, relancer `make_all <exp>` une fois de plus : toutes les tâches sont alors en cache, et seules les sorties sont redessinées.

Modifications du code de sortie, à vérifier sur les vraies valeurs :

- **T1** : le budget d'erreur et les lignes « 20 graines » / « la pire » sont fusionnés dans `t1_hyper.tex`, en unités de 10⁻³ et 10⁻⁴ (`tex_unc(..., exp=)`). Le nouveau tableau `t1_ablation.tex` est placé sous D1 ; `t1_budget.tex` n'est plus écrit.
- **T2** : `t2_sens.tex` réunit trois blocs : η₂, variation conjointe, domaine du PINN. `t2_eta2.tex`, `t2_domain.tex` et `t2_offgrid.tex` ne sont plus écrits. La légende de `t2_inventory` est maintenant au-dessus des panneaux.
- **T3** : `t3_value_vs_liquidity.tex` est en trois familles côte à côte, avec la demi-largeur maximale de l'IC à 95 % par famille.
- **T4** : les lignes longues de `t4_d4.tex` et `t4_decomposition.tex` sont découpées ; ces sorties sont déjà régénérées.

## 3. Rapport (`rapport/main.tex`) : textes à écrire une fois les vrais chiffres disponibles

Les marques `\todo{...}` en rouge sont dans le PDF : `grep -n todo rapport/main.tex`.

- [ ] **T1, Résultats**. Plan :
  - erreurs des deux solveurs (table 1) ;
  - séparation des erreurs (figure de convergence et bas de `tab:hyper`) : biais de pénalité ≈ −1.5·10⁻⁵, discrétisation 4.8·10⁻³ en O(1/N), écart d'optimisation de la politique ≈ 10⁻³, constant en N ;
  - comparaison homogène : sur le même problème discret, le PINN est à ≈ 2·10⁻⁴ et la politique à ≈ 10⁻³ ;
  - vitesse près de l'échéance : à kT = 5, erreur relative ≈ 3 pour le PINN, parce que v*(T)/v*(0) = 1/cosh 5 ≈ 0.013 ; l'inventaire est déjà presque nul, donc l'effet sur J est faible ;
  - hyperparamètres : le PINN est sensible au nombre d'itérations et à la profondeur, la politique est stable ;
  - 20 graines : une graine PINN à ε_q ≈ 0.06, à rapporter comme échec ;
  - V_θ précis au premier ordre, J au second.
- [ ] **T2, Résultats (a)–(b)**, à partir de `tab:t2` et `tab:t2sens` :
  - erreurs contre la formule fermée ;
  - gain estimé contre gain exact ;
  - effet du domaine (domaine de T1 contre domaine élargi) ;
  - erreur de couverture qui croît quand η₂ baisse.
- [ ] **D2** : le texte est écrit. Reste `\todo{d2c}`, le gain à c = 0.1 (figure `t2_d2` de droite et `t2_short`).
- [ ] **T3, Résultats et validation**, à partir de `tab:t3`, `tab:gen` et `tab:liq` :
  - contrôle ν = 0 ;
  - V_θ contre J_MC ;
  - accord PINN / politique sur le même problème ;
  - valeur de l'adaptativité avec son IC ;
  - sensibilité à Y₀ ;
  - généralisation par tranche de |z| ;
  - quand le gain est significatif (comparer la valeur à l'IC, en ν² et selon β).
- [ ] **D3** :
  - la stratégie adaptative traite plus vite quand y < E[Y_t] (liquidité meilleure que prévu) et plus lentement sinon (figure `t3_speed_vs_liquidity`) ;
  - donner la valeur de l'adaptativité en % du coût d'exécution |J_det| (`tab:liq`, `tab:t3`).
- [ ] **Tableau des échecs** :
  - f3 : politique entraînée en Y₀ = 0 et évaluée à Y₀ = −1 (`tab:t3`) ;
  - f4 : biais de V_θ ;
  - f5, f6 : couverture à η₂ = 10⁻³ ;
  - f7 : erreur relative quand le gain est inférieur à 1 % ;
  - f8 : facteur d'amélioration apporté par le domaine ;
  - fa1–fa4 : ablation de T1 (`tab:ablation`).
- [ ] **Conclusion** :
  - c1 : précision du PINN en T1–T2 ;
  - c4 : écart de la politique à son optimum discret.
- [ ] **Mise en page** :
  - recompiler ;
  - viser au plus 8 pages, figures comprises (7 pages actuellement, avec les données provisoires et sans les textes ci-dessus) ;
  - vérifier les débordements : `grep Overfull rapport/main.log` ;
  - vérifier que chaque flottant reste proche de son texte.

## 4. Vérifications finales

- [ ] Conformité au sujet :
  - chaque nombre en moyenne ± écart-type sur au moins 5 graines ;
  - chaque estimation Monte-Carlo avec son IC à 95 % ;
  - chaque affirmation appuyée par une figure ou un tableau du rapport ;
  - point décimal partout ;
  - ν, ν_T et w du PINN indiqués.
- [ ] `FAILURES.md` : ajouter les échecs T2/T3 du calcul complet, avec leurs chiffres.
- [x] Sorties obsolètes (plus produites par le code, non citées) retirées de `results/` le 08/12 à 14 h 10 :
  `t2_gain_map`, `t2_hedge_ratio`, `t3_value_vs_nu`, `t4_unbounded` (figures), `t2_gain.*`, `t3_value_vs_nu.*`,
  `t1_budget.tex`, `t2_eta2.tex`, `t2_domain.tex`, `t2_offgrid.tex` (tableaux).
- [ ] `uv run pytest -q`.
- [ ] Idéalement, un `make_all` final complet pour vérifier la reproductibilité avec des graines fixées.
- [ ] Rien n'a été commité : commiter seulement à la demande.
