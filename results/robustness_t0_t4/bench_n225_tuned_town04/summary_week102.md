### Resultados Benchmark de Robustez T0–T4 (Week 102) — `ResNet18Waypoints_CanonicalBEV_PID` en `Town04_Opt`

| Test | N | Successful Runs (%) | Collisions *(succ)* | Lane Inv. Broken *(succ)* | Lane Inv. NONE *(succ)* | Speed km/h *(succ)* | Dev Mean m *(succ)* | Progreso Medio Total (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T0** | 225 (224 ok) | **99.56%** | 0.00 | 1.01 | 0.00 | 24.35 | 0.118 | 99.5% |
| **T1** | 225 (174 ok) | **77.33%** | 0.02 | 4.37 | 0.00 | 24.31 | 0.674 | 81.4% |
| **T2** | 225 (223 ok) | **99.11%** | 0.00 | 1.02 | 0.00 | 24.36 | 0.119 | 99.2% |
| **T3** | 225 (225 ok) | **100.00%** | 0.00 | 1.38 | 0.00 | 24.50 | 0.170 | 99.8% |
| **T4_std** | 225 (0 ok) | **0.00%** | — | — | — | — | — | 22.6% |
| **T4_int** | 225 (0 ok) | **0.00%** | — | — | — | — | — | 15.4% |

> *Nota metodológica:* `Successful Runs (%)` se calcula sobre `N` total; `Collisions`, `Lane Inv. Broken`, `Lane Inv. NONE`, `Speed` y `Dev Mean` se promedian exclusivamente sobre episodios exitosos (`goal_reached == 1`).
