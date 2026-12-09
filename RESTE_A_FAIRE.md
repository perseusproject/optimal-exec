# Reste à faire (état au 2026-12-09)

## 1. État

- **Calculs** : T1 à T4 sont complets et en cache (`results/raw/full/<exp>/*.pkl`). Aucun processus ne tourne.
  `uv run python -m optimal_exec.make_all <exp> --processes 1` redessine figures et tableaux depuis le cache en environ 2 s.
- **Rapport** (`rapport/main.pdf`) : complet, sans aucune marque `\todo`. Il fait 8 pages, la limite du sujet, dont environ 3/4 de page libre en page 8. Aucun débordement ; chaque flottant est près de son texte.
- **Tests** : `uv run pytest -q` passe (77 tests, dont `tests/test_reporting.py` pour les règles d'affichage).
- **`FAILURES.md`** : les échecs de T2 et T3 (E12 à E15) et les erreurs de présentation corrigées (E16) y sont ajoutés.
- **Git** : rien n'est commité. Commiter seulement à la demande.

## 2. Réservé pour la fin (calculs lourds, à lancer sur accord)

1. **`make_all` complet sans cache**, pour vérifier la reproductibilité avec des graines fixées.
   - Durée : plusieurs heures, avec 13 processus et le GPU.
   - Procédure : déplacer `results/raw/full` (sans l'effacer), lancer `make_all`, puis comparer les tableaux.
   - Tuer le parent ne tue pas les enfants : en cas d'arrêt, lancer `pgrep -fl "optimal_exec|multiprocessing"` et tuer ce qui reste.
2. ~~Remède aux solutions fausses du PINN de T2~~ : fait le 09/12. Chaque graine a deux initialisations, puis des relances tant que la perte finale dépasse 10⁻⁴ (8 au plus). Plus aucune graine n'est fausse ; détails en E12 de `FAILURES.md`.

## 3. Revue de mise en forme et de précision (08/12 au soir), faite

- Sections 1–2 aérées : objectif et hamiltonien en équations centrées, méthodes en paragraphes, protocole en liste.
- Résultats de T1 à T4 découpés en paragraphes courts ; espacement entre paragraphes et lignes de tableau augmenté ; `\raggedbottom`.
- Colonnes redondantes retirées (gain estimé de T2, J_MC de T3, erreur sur J de la sensibilité de T2, max |J*| de D4) ; unités fixes par colonne ; 3 chiffres significatifs au plus pour les valeurs Monte-Carlo ; zéros numériques affichés 0.
- Tableau des échecs en `longtable`, section 7 sur une nouvelle page ; lignes « petits gains » et « GPU sans float64 » retirées (ce ne sont pas des échecs).
- Deux bugs trouvés et corrigés : ligne « J de 0 à 0 » de la table D4 (variable écrasée) ; courbes de niveau de la carte du gain D2 tronquées (échelle log posée après `clabel`).

## 3 bis. Revue de mise en forme et de cohérence (faite le 08/12)

- **Écarts-types :**
  - temps de calcul sans ± ;
  - populations bimodales : graines fausses comptées à part (T2, T4) ;
  - entraînement non borné : donné en plage ;
  - Monte-Carlo de T3 : valeur arrondie à l'IC quand les graines s'accordent ; IC nul à ν = 0 ;
  - écart-type ≥ 10 arrondi au premier chiffre significatif ;
  - échelles log : médiane et min–max.
- **Tableaux allégés :**
  - T1 sans les lignes « lots » ;
  - T2 principal : ρ = 0.9 une seule fois, sur 20 graines ;
  - T2 sensibilité en unités fixes par colonne (%, 10⁻⁵, 10⁻² %) ;
  - T3 liquidité sans la ligne ν = 0, qui figure dans la table T3 ;
  - T3 généralisation en 2 lignes.
- **Lignes ajoutées parce qu'elles montrent un échec :** T2 η₂ = 3·10⁻³ (4 graines fausses sur 5) et η₂ = 10⁻³ sur le domaine élargi (4 sur 5).
- **Nombres du texte revérifiés contre les données :** D3 corrigé (12 fois moins vite à y = +2 ; rapport de 0.8 à 1.4 à t = 0.9).
- **Conformité au sujet :**
  - point décimal partout ;
  - chaque nombre en moyenne ± écart-type sur au moins 5 graines, ou plage explicite ;
  - IC à 95 % pour chaque estimation Monte-Carlo ;
  - ν, ν_T et w du PINN indiqués ;
  - chaque affirmation renvoie à une table ou une figure.

## 4. Réponse à la revue (09/12), faite

- T1 relancé à 2·10⁴ itérations, et le texte mis à jour.
- Ajouts au texte :
  - la Riccati en d = 1 ;
  - la frontière de D2 ;
  - la sélection des initialisations (« winner's curse ») ;
  - le float32 en T3 ;
  - la résilience exponentielle en T4.
- Le rapport fait 8 pages, sans boîte trop pleine ; 77 tests passent.

## 5. Seconde revue (09/12), faite

Les points ont été confrontés aux consignes (`LRR_projets_validation.pdf`, §1.1 et §1.2).
- **Échecs :** trois erreurs de mesure (Euler à l'évaluation, gain au point gauche, gain de T2 biaisé) sont regroupées sur une seule ligne. Rien n'est supprimé : la règle 4 demande d'indiquer ce qui n'a pas marché.
- **Synthèse :** table 14 (PINN contre politique : précision, robustesse, coût, généralisation).
- **Implications pratiques :** une phrase en D2, une en D4.
- **Code :** « Le code est joint » dans le protocole.
- **README :** durées signalées comme anciennes.
- Le rapport fait 8 pages, sans boîte trop pleine.

Reste avant le rendu :
- le `make_all` complet sans cache, puis reporter sa durée dans le README et éventuellement dans le protocole ;
- retirer les `make_*.log` de la racine.

## 6. Condensation (09/12), faite

Le rapport ne garde que ce qui sert le correcteur ; le détail reste dans les csv/md de `results/tables/` et dans `FAILURES.md`.
- **Tables retirées :**
  - ablation de T1 (résumée dans le tableau des échecs) ;
  - généralisation de T3 ;
  - sensibilité du PINN de T4.
- **Tables réduites, dans les générateurs :**
  - hyperparamètres de T1 : principal, itérations ÷2 et ×2, pire de 20 graines, même problème discret ;
  - sensibilité de T2 : bloc η₂, ρ = 0.2 et γ = 0.05 (pour D2), domaine T1 contre domaine actuel ;
  - T3 : Y₀ ∈ {−1, 0, +1} et le contrôle ν = 0 ;
  - contrainte de T4 : sans la colonne Γ symétrique.
- **Tableau des échecs :** sans la ligne « erreurs de mesure » ni la ligne « valeur V_θ » (déjà dans les limites).
- **Texte :** dérivation de T2(a) ajoutée ; paragraphes de T1 et T4 fusionnés.
- 8 pages, de la place libre en fin de section 6 et de section 8.

## 7. Révision éditoriale (09/12), faite

- **Protocole :** les métriques (ε_q, ε_v, ε_v^T, ε_J, ε_V), le critère d'une solution « fausse » et la règle d'arrondi à l'IC y sont définis une seule fois.
- **Légendes :** réduites à ce qui est tracé, la référence, le nombre de graines et l'IC.
- **Section 7 :** un index sec (échec / cause / remède et renvoi).
- **Texte :**
  - phrase « effet de dénominateur » à kT = 5 ;
  - redites T4(a) et conclusion retirées ;
  - paragraphes longs coupés (T2, D3, D4) ;
  - table ν/β avec sa légende à côté.
- 8 pages, 0 boîte trop pleine.
- À faire : le diagnostic du coin en T4, puis le `make_all` complet.

## 8. Lot du 09/12 (fait)

- Test sur copie propre : `uv sync` + `make_all --quick` sans cache, OK en 35 min, et le rapport compile.
- T1 ×4 itérations : ajouté à la table des hyperparamètres.
- Diagnostic du PINN de T4 : intégré en T4 et au tableau des échecs.
- Le saut de page forcé avant la section 7 est retiré : 8 pages.
- Reste : le `make_all` complet sans cache (il recalculera aussi la ligne ×4 de T1), puis les durées dans le README.
