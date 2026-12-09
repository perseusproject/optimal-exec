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
