# Profilowanie GPU w PyTorch — NVIDIA Nsight Systems & Nsight Compute

Repozytorium demonstracyjne przedstawiające praktyczne wykorzystanie narzędzi **NVIDIA Nsight Systems (`nsys`)** oraz **NVIDIA Nsight Compute (`ncu`)** do identyfikacji wąskich gardeł i optymalizacji treningu sieci splotowej (CNN) w środowisku PyTorch.

## Cel projektu

Porównanie dwóch implementacji tego samego modelu `SimpleCNN` (`3x Conv2d + BatchNorm2d + ReLU + MaxPool2d + Linear`, obrazy syntetyczne `64x64 RGB`, batch `128`):

1. **`cnn_baseline.py` (wersja bazowa):**
   - Jednowątkowy `DataLoader` (`num_workers=0`, `pin_memory=False`).
   - Synchroniczny transfer danych RAM $\rightarrow$ VRAM (`.to(device)`).
   - Wymuszona synchronizacja CPU–GPU w każdym kroku pętli (`loss.item()`).
   - Obliczenia w pojedynczej precyzji (`FP32` / `TF32`).

2. **`cnn_optimized.py` (wersja zoptymalizowana):**
   - Wieloprocesowe ładowanie danych z pamięcią *page-locked* (`num_workers=4`, `pin_memory=True`, `persistent_workers=True`).
   - Asynchroniczny transfer DMA (`non_blocking=True`).
   - Akumulacja straty bezpośrednio na tensorze GPU (odczyt `.item()` wyłącznie raz na koniec epoki).
   - *Automatic Mixed Precision* (`torch.amp.autocast('cuda')` w `FP16` + `GradScaler`) oraz `zero_grad(set_to_none=True)`.

---

## Struktura repozytorium

- `cnn_baseline.py` — skrypt bazowy z instrumentacją NVTX oraz `cudaProfilerApi`.
- `cnn_optimized.py` — skrypt zoptymalizowany z analogiczną instrumentacją.
- `profile.sh` — skrypt automatyzujący generowanie raportów dla `nsys` oraz `ncu`.
- `profiles/` — wygenerowane raporty `.nsys-rep` oraz `.ncu-rep` gotowe do otwarcia w GUI (`nsys-ui`, `ncu-ui`).
- `docs/` — prezentacja (`narzedzia_profilowania_gpu.pptx`) oraz zrzuty ekranu z analizy.

---

## Wyniki pomiarów

Środowisko testowe: Linux Mint, GPU: **NVIDIA GeForce RTX 3060 Laptop GPU (Compute Capability 8.6)**, PyTorch + CUDA.

### 1. Analiza makro (Nsight Systems)

| Metryka | Baseline (`cnn_baseline.py`) | Optimized (`cnn_optimized.py`) | Zmiana |
| :--- | :---: | :---: | :---: |
| Czas `Epoch_0` (z inicjalizacją workerów) | `3,978 s` | `3,136 s` | `-21,2%` |
| Czas `Epoch_1` (czysta epoka robocza) | `3,815 s` | `2,319 s` | **`-39,2%` (`1,65x` szybciej)** |
| Liczba wątków procesu | `9` | `14` (4 workery + `pt_data_pin`) | Równoległy transfer H2D |
| Synchronizacja `cudaStreamSynchronize` | Po każdym batchu (`~115 ms`) | Raz na koniec epoki | Eliminacja przestojów CPU |

![Porównanie osi czasu w Nsight Systems](docs/nsys-results.png)

### 2. Analiza mikro (Nsight Compute — warstwa `Conv2d`)

| Metryka kernela splotowego | Baseline (`FP32` / `TF32`) | Optimized (`FP16` / AMP) | Zmiana |
| :--- | :---: | :---: | :---: |
| Czas trwania pojedynczego kernela (`Duration`) | `12,66 ms` (`10,35M` cykli) | `8,11 ms` (`6,63M` cykli) | **`-35,9%` (`1,56x` szybciej)** |
| Obciążenie VRAM (`DRAM Throughput`) | `12,29%` | `7,44%` | **`-39,5%` ruchu w pamięci** |
| Rozmiar danych tensora | `4 B` / wartość | `2 B` / wartość (`-50%` ruchu w pamięci) | Mniejsza presja na `L2 Cache` |
| Jednostki wykonawcze | Tensor Cores (`TF32`) / FP32 | **Tensor Cores (`FP16`)** | Szybsze karmienie jednostek SM |

## Analiza kernela w Nsight Compute (baseline)
![Analiza kernela w Nsight Compute (baseline)](docs/ncu-results-baseline.png)

## Analiza kernela w Nsight Compute (optimized)
![Analiza kernela w Nsight Compute (optimized)](docs/ncu-results-optimized.png)

---

## Uruchomienie lokalne

### Instalacja zależności
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
