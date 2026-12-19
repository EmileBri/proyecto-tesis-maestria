# Especificaciones de hardware en Google Colab Pro

Fecha de registro: `2026-10-19T19:10:54Z` (ver datos completos en `reporte_hardware_colab.json`).

| Componente | Colab estándar (referencia) | Instancia usada en experimentos | Relación |
|---|---|---|---|
| GPU | NVIDIA Tesla T4 (Turing 7.5) | NVIDIA A100-SXM4-80GB (Ampere 8.0) | Arquitectura datacenter SXM4 |
| VRAM | ~15.0 GB GDDR6 | 79.25 GB HBM2e | ~5.3x memoria GPU |
| Ancho de banda GPU | ~320 GB/s | ~1,555-2,000 GB/s | ~5x ancho de banda |
| Precisión Tensor Cores | FP16 | BF16 / TF32 / FP16 nativo | Soporte nativo BF16 |
| RAM del sistema | ~12.7 GB | 167.05 GB (High-RAM) | ~13.2x RAM |
| vCPUs | 2 vCPUs | 12 vCPUs | 6x hilos |
| Disco local SSD | 70-100 GB | 235.68 GB SSD | ~2.4x almacenamiento |
| Asignación | Instancia compartida | Unidades de cómputo dedicadas | Menor probabilidad de corte |
