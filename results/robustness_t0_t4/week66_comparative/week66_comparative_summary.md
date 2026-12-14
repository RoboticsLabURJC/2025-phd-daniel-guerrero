# Comparativa Consolidada Semana 66 — Local vs. Público y Ablación Multi-Arquitectura

## 1. Métricas de Validación Offline y Eficiencia en GPU (RX 6750 XT)

| Modelo | Params (M) | Tamaño (MB) | Latencia (ms) | FPS | Val Loss | ADE (m) | Lat@6m (m) | Lat@10m (m) | FDE@20m (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (Bench2Drive 50/50)** | 11.64 | 44.5 | 1.80 | 557.1 | 0.06136 | 0.4717 | 0.1011 | 0.1253 | 0.9223 |
| **ResNet-18 (Local DAgger Completo)** | 11.64 | 44.5 | 1.80 | 556.0 | 0.15642 | 0.5561 | 0.2011 | 0.4406 | 1.1949 |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | 11.64 | 44.5 | 1.80 | 556.1 | 0.07641 | 0.3916 | 0.1410 | 0.3202 | 0.8374 |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | 28.30 | 108.0 | 7.83 | 127.6 | 0.09206 | 0.6733 | 0.1053 | 0.1529 | 1.3732 |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | 3.74 | 14.6 | 7.90 | 126.6 | 0.10363 | 0.7123 | 0.1264 | 0.1963 | 1.4475 |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | 11.05 | 42.5 | 9.07 | 110.2 | 0.05967 | 0.4569 | 0.0976 | 0.1285 | 0.8898 |

## 2. Bloque 1 — Dataset Local (DAgger) vs. Dataset Público (Bench2Drive) en Town04_Opt

| Modelo | Test | N (`ok`) | Éxito (%) | Colisiones *(ok)* | Inv. Broken *(ok)* | Vel. km/h *(ok)* | Dev Mean m *(ok)* | Progreso Total (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (Bench2Drive 50/50)** | T0 | 225 (`224`) | **99.56%** | 0.00 | 1.01 | 24.35 | 0.118 | 99.5% |
| **ResNet-18 (Bench2Drive 50/50)** | T1 | 225 (`174`) | **77.33%** | 0.02 | 4.37 | 24.31 | 0.674 | 81.4% |
| **ResNet-18 (Bench2Drive 50/50)** | T2 | 225 (`223`) | **99.11%** | 0.00 | 1.02 | 24.36 | 0.119 | 99.2% |
| **ResNet-18 (Bench2Drive 50/50)** | T3 | 225 (`225`) | **100.00%** | 0.00 | 1.38 | 24.50 | 0.170 | 99.8% |
| **ResNet-18 (Bench2Drive 50/50)** | T4_std | 225 (`0`) | **0.00%** | — | — | — | — | 22.6% |
| **ResNet-18 (Bench2Drive 50/50)** | T4_int | 225 (`0`) | **0.00%** | — | — | — | — | 15.4% |
| **ResNet-18 (Local DAgger Completo)** | T0 | 45 (`0`) | **0.00%** | — | — | — | — | 16.9% |
| **ResNet-18 (Local DAgger Completo)** | T1 | 45 (`0`) | **0.00%** | — | — | — | — | 36.3% |
| **ResNet-18 (Local DAgger Completo)** | T2 | 45 (`0`) | **0.00%** | — | — | — | — | 40.3% |
| **ResNet-18 (Local DAgger Completo)** | T3 | 45 (`0`) | **0.00%** | — | — | — | — | 64.9% |
| **ResNet-18 (Local DAgger Completo)** | T4_std | 45 (`0`) | **0.00%** | — | — | — | — | 24.1% |
| **ResNet-18 (Local DAgger Completo)** | T4_int | 45 (`0`) | **0.00%** | — | — | — | — | 29.8% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T0 | 45 (`0`) | **0.00%** | — | — | — | — | 15.7% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T1 | 45 (`0`) | **0.00%** | — | — | — | — | 13.2% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T2 | 45 (`0`) | **0.00%** | — | — | — | — | 9.5% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T3 | 45 (`0`) | **0.00%** | — | — | — | — | 20.1% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T4_std | 45 (`0`) | **0.00%** | — | — | — | — | 13.2% |
| **ResNet-18 (Local DAgger Filtrado 50/50)** | T4_int | 45 (`0`) | **0.00%** | — | — | — | — | 8.8% |

## 3. Bloque 2 — Ablación de Arquitecturas (ResNet-18 vs. ConvNeXt-Tiny vs. FastViT) en Town04_Opt

| Modelo | Test | N (`ok`) | Éxito (%) | Colisiones *(ok)* | Inv. Broken *(ok)* | Vel. km/h *(ok)* | Dev Mean m *(ok)* | Progreso Total (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (Bench2Drive 50/50)** | T0 | 225 (`224`) | **99.56%** | 0.00 | 1.01 | 24.35 | 0.118 | 99.5% |
| **ResNet-18 (Bench2Drive 50/50)** | T1 | 225 (`174`) | **77.33%** | 0.02 | 4.37 | 24.31 | 0.674 | 81.4% |
| **ResNet-18 (Bench2Drive 50/50)** | T2 | 225 (`223`) | **99.11%** | 0.00 | 1.02 | 24.36 | 0.119 | 99.2% |
| **ResNet-18 (Bench2Drive 50/50)** | T3 | 225 (`225`) | **100.00%** | 0.00 | 1.38 | 24.50 | 0.170 | 99.8% |
| **ResNet-18 (Bench2Drive 50/50)** | T4_std | 225 (`0`) | **0.00%** | — | — | — | — | 22.6% |
| **ResNet-18 (Bench2Drive 50/50)** | T4_int | 225 (`0`) | **0.00%** | — | — | — | — | 15.4% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T0 | 45 (`2`) | **4.44%** | 0.00 | 2.00 | 24.63 | 3.676 | 32.4% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T1 | 45 (`13`) | **28.89%** | 0.00 | 4.31 | 24.55 | 3.502 | 48.0% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T2 | 45 (`13`) | **28.89%** | 0.31 | 2.00 | 24.54 | 1.235 | 66.2% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T3 | 45 (`39`) | **86.67%** | 0.13 | 1.92 | 24.74 | 0.225 | 99.9% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T4_std | 45 (`1`) | **2.22%** | 26.00 | 39.00 | 20.92 | 5.363 | 23.7% |
| **ConvNeXt-Tiny (Bench2Drive 50/50)** | T4_int | 45 (`0`) | **0.00%** | — | — | — | — | 13.6% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T0 | 45 (`1`) | **2.22%** | 0.00 | 4.00 | 23.66 | 3.519 | 17.6% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T1 | 45 (`11`) | **24.44%** | 0.00 | 8.09 | 23.64 | 3.567 | 36.4% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T2 | 45 (`5`) | **11.11%** | 0.00 | 5.80 | 23.70 | 2.642 | 31.8% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T3 | 45 (`8`) | **17.78%** | 0.00 | 11.88 | 23.80 | 2.934 | 39.4% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T4_std | 45 (`0`) | **0.00%** | — | — | — | — | 10.6% |
| **FastViT-T8 desde cero (Bench2Drive 50/50)** | T4_int | 45 (`0`) | **0.00%** | — | — | — | — | 5.1% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T0 | 45 (`35`) | **77.78%** | 0.00 | 4.46 | 24.32 | 0.405 | 86.5% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T1 | 45 (`29`) | **64.44%** | 0.00 | 7.07 | 24.26 | 0.497 | 73.7% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T2 | 45 (`44`) | **97.78%** | 0.00 | 4.91 | 24.37 | 0.349 | 99.2% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T3 | 45 (`34`) | **75.56%** | 0.00 | 3.71 | 24.57 | 0.146 | 97.8% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T4_std | 45 (`0`) | **0.00%** | — | — | — | — | 21.4% |
| **FastViT-SA12 Preentrenado (Bench2Drive 50/50)** | T4_int | 45 (`0`) | **0.00%** | — | — | — | — | 18.0% |
