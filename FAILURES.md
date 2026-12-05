# Journal des échecs

Alimente la section « Échecs et limites » du rapport (critère Clarté, 4 pts).
Pour chaque entrée : date, tâche, ce qui a été tenté, symptôme, cause identifiée, ce qui a été fait.

| Date | Tâche | Tentative | Symptôme | Cause | Suite donnée |
|---|---|---|---|---|---|
| 2026-12-05 | Infra | `optimal_speed` pour φ > 1 | Gradient NaN en p = 0 | v* ∝ \|p\|^{1/φ} a une pente infinie en 0 | Sans objet pour le projet (φ ∈ {1, 0.5}) ; documenté dans `model.py` |
