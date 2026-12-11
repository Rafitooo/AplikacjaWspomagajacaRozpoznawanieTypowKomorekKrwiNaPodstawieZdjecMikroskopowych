
# Aplikacja wspomagająca rozpoznawanie typów komórek krwi na podstawie obrazów mikroskopowych

Projekt realizowany w ramach pracy inżynierskiej na kierunku **Inżynieria Biomedyczna** (specjalność: Informatyka w Medycynie) na Politechnice Gdańskiej.

**Autor:** Rafał Kruszewski

Aplikacja internetowa umożliwia klasyfikację obrazów białych krwinek do 13 klas z wykorzystaniem wytrenowanych sieci ResNet18, ResNet50 i ResNet152. System udostępnia dwa główne widoki: **Laboratorium**, przeznaczone do klasyfikacji obrazów oraz przeglądania zbioru WBCBench2026, i **Deweloper**, umożliwiający analizę wyników uczenia i ewaluacji modeli.

Aplikacja umożliwia również dodawanie kolejnych modeli z rodziny ResNet po ich wytrenowaniu w notatniku Jupyter. Dostępne modele są wykrywane automatycznie na podstawie zapisanych wag i raportów testowych.

> **Uwaga:** Projekt ma charakter badawczy i demonstracyjny. Wynik klasyfikacji nie zastępuje oceny specjalisty i nie powinien stanowić samodzielnej podstawy decyzji diagnostycznych.

---

## Interfejs aplikacji

### Laboratorium

Widok przeznaczony do analizy pojedynczych obrazów mikroskopowych. Umożliwia:

- przesłanie obrazu w formacie JPG, JPEG lub PNG oraz jego podgląd i powiększanie;
- klasyfikację obrazu aktywnym modelem ResNet;
- wyświetlenie przewidzianej klasy wraz z wynikiem procentowym, dwóch kolejnych propozycji oraz rozkładu prawdopodobieństw dla wszystkich 13 klas;
- przeglądanie historii wcześniejszych analiz;
- zapisanie ręcznej korekty etykiety w historii analizy (korekta **nie uruchamia ponownego treningu**).

![Laboratorium — wynik klasyfikacji obrazu](screenshots/interfejs_laboratorium_wynik.png)

### Laboratorium — Przegląd zbioru

W Laboratorium dostępna jest również zakładka **Przegląd zbioru**, umożliwiająca przeglądanie obrazów mikroskopowych ze zbioru WBCBench2026.

Użytkownik może wybrać jeden z trzech zbiorów:

- **Treningowy** — przeglądanie obrazów pochodzących z `phase1_train` oraz `phase2_train`. Dla zdjęć treningowych aplikacja nie oblicza ani nie wyświetla predykcji.
- **Walidacyjny** — przeglądanie obrazów walidacyjnych oraz sprawdzanie wyników ich klasyfikacji.
- **Testowy** — przeglądanie obrazów testowych oraz analiza poprawnych i błędnych rozpoznań.

Dla zbiorów walidacyjnego i testowego można wybrać jeden z dostępnych modeli ResNet i przeglądać wyniki klasyfikacji poszczególnych obrazów.

Dla modeli ResNet18, ResNet50 i ResNet152 w projekcie znajdują się wcześniej obliczone predykcje dla zbiorów walidacyjnego i testowego. Po przygotowaniu lokalnej kopii WBCBench2026 aplikacja automatycznie wczytuje te wyniki, bez konieczności ponownego klasyfikowania wszystkich obrazów, pod warunkiem zgodności danych i wag.

W przypadku wytrenowania nowego modelu, dla którego predykcje nie zostały jeszcze zapisane, aplikacja automatycznie rozpoczyna ich obliczanie. Wyniki są następnie zapisywane lokalnie w katalogu `src/dataset_predictions/` i wykorzystywane przy kolejnych otwarciach zakładki. Nie jest wymagane ręczne uruchamianie obliczeń za pomocą przycisku.

Galeria umożliwia filtrowanie obrazów według:

- rzeczywistej klasy komórki;
- klasy przewidzianej przez model (walidacja i test);
- poprawności klasyfikacji (walidacja i test);
- nazwy pliku.

Zdjęcia są doładowywane podczas przewijania galerii. Po kliknięciu miniatury otwiera się podgląd zawierający nazwę pliku i rzeczywistą klasę komórki. Dla obrazów walidacyjnych i testowych, gdy predykcje są dostępne, wyświetlane są także przewidziana klasa, wynik procentowy oraz trzy najwyższe wyniki modelu (Top-3).

Do korzystania z Przeglądu zbioru potrzebne są lokalne obrazy WBCBench2026 w katalogu `data/wbcbench/`. Do samej analizy pojedynczego przesłanego obrazu pełny zbiór danych nie jest wymagany.

![Laboratorium — przegląd zbioru](screenshots/widok_przeglad_zbioru.png)

### Deweloper

Widok służący do przeglądania zapisanych raportów treningu i ewaluacji. Dostępne są:

- **dwa niezależne wybory modelu**: model do analizy wyników oraz model aktywny w laboratorium;
- rozkład liczebności 13 klas w zbiorach treningowym, walidacyjnym i testowym;
- krzywe uczenia: funkcja straty i Macro F1;
- metryki ewaluacyjne: Macro F1, Precision, Recall i Balanced Accuracy;
- macierze pomyłek;
- porównanie wyników wszystkich dostępnych modeli ResNet posiadających zapisane raporty ewaluacji;
- filtrowanie wyników według klasy leukocytu oraz zbioru walidacyjnego lub testowego.

Wyświetlanie rozkładu liczebności klas wymaga pliku `data/wbcbench/dataset_info.json`, generowanego automatycznie przez skrypt `src/dataset_download.py`.

Listy wyboru modeli są tworzone automatycznie na podstawie zapisanych checkpointów i raportów testowych. Początkowo dostępne są trzy wytrenowane modele: ResNet18, ResNet50 i ResNet152.

Po zakończeniu treningu kolejnego modelu, np. ResNet34 lub ResNet101, i zapisaniu wymaganych plików nowy model pojawia się w panelu Deweloper oraz może zostać wybrany do klasyfikacji obrazów w Laboratorium. Samo utworzenie pustego katalogu modelu nie powoduje dodania go do listy.

![Deweloper - ewaluacja wybranego modelu](screenshots/interfejs_deweloper_ewaluacja.png)

![Deweloper - macierz pomyłek](screenshots/interfejs_deweloper_macierz_pomylek.png)

![Deweloper - porównanie trzech architektur](screenshots/interfejs_deweloper_porownanie.png)

![Deweloper - rozkład klas](screenshots/interfejs_deweloper_rozklad_klas.png)

---

## Wykorzystany zbiór danych

Do trenowania i oceny modeli wykorzystano **WBCBench2026**, wariant obrazów **`pristine`**, obejmujący 55 002 obrazy białych krwinek.

| Oficjalny podzbiór | Katalog w projekcie | Liczba obrazów | Wykorzystanie |
|---|---|---:|---|
| `phase1_train` | `phase1_train/` | 8 288 | Trening |
| `phase2_train` | `phase2_train/` | 24 897 | Trening |
| `phase2_eval` | `val/` | 5 350 | Walidacja |
| `phase2_test` | `test/` | 16 467 | Test końcowy |
| **Razem** | | **55 002** | |

Podczas standardowego treningu **łączone są oba podzbiory treningowe**, czyli `phase1_train` i `phase2_train` (33 185 obrazów). Walidacja i test pozostają odrębne.

Przetwarzanie danych korzysta również z identyfikatorów `patient_hash`, aby uwzględnić liczbę obrazów należących do poszczególnych przypadków.

Rozpoznawane klasy:

`BA`, `BL`, `BNE`, `EO`, `LY`, `MMY`, `MO`, `MY`, `PC`, `PLY`, `PMY`, `SNE`, `VLY`.

**Źródło danych:** [WBCBench2026 — strona projektu](https://xudong-ma.github.io/WBCBench2026-Robust-White-Blood-Cell-Classification/)

Skrypt `src/dataset_download.py` pobiera dane z repozytorium `Xin-Tian/wbcbench2026` w serwisie Hugging Face i wymaga odpowiednich uprawnień dostępu. Ze względu na warunki dostępu oryginalne obrazy oraz ich metadane nie są dołączone do repozytorium projektu.

---

## Trening modeli

Proces uczenia znajduje się w notatniku `src/training.ipynb`.

Wykorzystano metodę **Transfer Learning** z wagami wstępnie wytrenowanymi na ImageNet. Ostatnią warstwę klasyfikacyjną każdej sieci dostosowano do rozpoznawania 13 klas leukocytów.

### Wykorzystane architektury

W ramach przeprowadzonych eksperymentów wytrenowano i oceniono trzy architektury:

- **ResNet18**
- **ResNet50**
- **ResNet152**

Kod treningowy umożliwia również trenowanie dodatkowych architektur ResNet34 i ResNet101, a także ponowne trenowanie obsługiwanych architektur w ramach oddzielnych eksperymentów, np. `resnet50_v2`.

Nowe modele nie są domyślnie dostępne w aplikacji. Pojawiają się dopiero po zakończeniu treningu oraz zapisaniu checkpointu i raportu testowego.

### Przygotowanie danych i trening

- zmiana rozmiaru obrazów do **368 × 368 pikseli**;
- normalizacja zgodna ze statystykami ImageNet;
- augmentacja obrazów treningowych;
- optymalizator **AdamW**;
- funkcja straty **CrossEntropyLoss** z `label_smoothing=0.05`;
- **patient-aware WeightedRandomSampler** uwzględniający nierównowagę klas i liczbę obrazów pochodzących z poszczególnych przypadków;
- harmonogram zmiany współczynnika uczenia **ReduceLROnPlateau**;
- mechanizm **Early Stopping**;
- obliczenia AMP przy wykorzystaniu GPU z obsługą CUDA.

### Etapy treningu

Proces uczenia składa się z dwóch etapów:

**Etap 1 — trening całej sieci**

Trenowane są wszystkie warstwy modelu. Proces trwa maksymalnie 30 epok i może zostać zakończony wcześniej przez mechanizm Early Stopping.

**Etap 2 — dostrajanie klasyfikatora FC**

Po zakończeniu pierwszego etapu wczytywany jest najlepszy zapisany checkpoint. Pozostałe warstwy zostają zamrożone, a dalszemu uczeniu podlega jedynie końcowa warstwa `fc`.

Podczas dostrajania stosowane jest silniejsze balansowanie klas. Etap może trwać maksymalnie 10 epok, a mechanizm Early Stopping zatrzymuje go po 4 kolejnych epokach bez poprawy.

Najlepszy model wybierany jest na podstawie wartości **Macro F1 uzyskanej na zbiorze walidacyjnym**.

### Zapisywanie wyników

Każdy model ma osobny katalog w `src/reports/`.

Zapisywane są:

- najlepsze wagi modelu (`.pth`);
- parametry treningu (`training_params.json`);
- historia uczenia (`training_history.json`);
- wyniki ewaluacji walidacyjnej i testowej (`.json`);
- wykresy funkcji straty i Macro F1;
- macierze pomyłek dla zbiorów walidacyjnego i testowego.

### Dodawanie kolejnych modeli ResNet

Trening kolejnego modelu odbywa się w notatniku `src/training.ipynb`.

Aby wybrać architekturę, należy zmienić parametr `MODEL_NAME` w pierwszej komórce kodu, np.:

```python
MODEL_NAME = "resnet34"
```

Możliwe jest również wykonanie drugiego eksperymentu dla tej samej architektury bez nadpisywania poprzednich wyników:

```python
MODEL_NAME = "resnet50_v2"
```

W takim przypadku wykorzystywana jest architektura ResNet50, natomiast wyniki treningu zapisywane są w osobnym katalogu `src/reports/resnet50_v2/`.

Po ukończeniu treningu i ewaluacji aplikacja wykrywa nowy model na podstawie zapisanych plików `best_<MODEL_NAME>_wbc.pth` oraz `test_metrics.json`. Model pojawia się na listach wyboru w Laboratorium, Przeglądzie zbioru oraz Deweloperze.

Trening odbywa się wyłącznie w notatniku Jupyter, a nie w interfejsie aplikacji.

---

## Wyniki na zbiorze testowym

Wyniki modeli klasyfikujących **13 klas leukocytów**:

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| ResNet18 | 95,28% | 67,64% | 71,35% | **68,80%** |
| ResNet50 | **95,57%** | 67,30% | 71,01% | 68,68% |
| ResNet152 | 94,42% | 65,59% | 72,01% | 67,97% |

Wartości Precision i Recall obliczono jako średnie arytmetyczne wyników dla wszystkich 13 klas. Tak obliczany Recall jest równoważny Balanced Accuracy, dlatego nie przedstawiono go jako osobnej kolumny.

Wszystkie trzy architektury uzyskały zbliżone wyniki ogólne. Najwyższą wartość Macro F1 osiągnął model ResNet18.

Skuteczność klasyfikacji jest jednak zróżnicowana w zależności od klasy leukocytu.

Przykładowo model ResNet50 osiągnął wysokie wartości F1 dla klas:

- **SNE:** 98,42%;
- **EO:** 98,18%;
- **LY:** 97,15%;
- **BA:** 96,52%;
- **MO:** 95,29%.

Znacznie słabsze rezultaty uzyskano dla wybranych klas, w szczególności:

- **BNE:** 46,46%;
- **PC:** 0,00%;
- **PLY:** 0,00%.

Jedną z możliwych przyczyn jest nierównomierna liczebność danych treningowych oraz niewielka liczba niezależnych przypadków reprezentujących niektóre klasy.

Uzyskane modele mają charakter eksperymentalny i nie są zwalidowane do samodzielnego zastosowania diagnostycznego.

---

## Uruchomienie projektu

### Wymagania

- Python 3.11 (zalecana wersja 3.11.9);
- biblioteki wymienione w `requirements.txt`;
- wagi oraz raport testowy przynajmniej jednego wytrenowanego modelu ResNet;
- przeglądarka internetowa;
- Git i Git LFS w przypadku klonowania repozytorium.

Aplikacja może wykonywać klasyfikację na CPU lub GPU obsługującym CUDA. Plik `requirements.txt` zawiera zależności PyTorch dla CUDA 12.1.

Do klasyfikacji pojedynczych przesłanych zdjęć nie jest wymagany pełny zbiór WBCBench2026. Aby korzystać z zakładki **Przegląd zbioru**, użytkownik musi posiadać jego lokalną kopię.

### Pobranie projektu

**Zalecany sposób — Git i Git LFS**

1. Zainstaluj Git i Git LFS.
2. W terminalu wykonaj:

   ```powershell
   git lfs install
   git clone https://github.com/Rafitooo/AplikacjaWspomagajacaRozpoznawanieTypowKomorekKrwiNaPodstawieZdjecMikroskopowych.git
   ```

3. Przejdź do pobranego katalogu projektu i wykonaj:

   ```powershell
   git lfs pull
   ```

Dzięki temu pobrane zostaną rzeczywiste pliki wag modeli `.pth`, przechowywane za pomocą Git LFS, o ile zostały opublikowane w repozytorium.

**Alternatywnie — pobranie ZIP-a**

Projekt można pobrać przez **Code → Download ZIP**, pod warunkiem że w ustawieniach repozytorium włączono opcję **Include Git LFS objects in archives** i wagi zostały prawidłowo przesłane do Git LFS.

Po rozpakowaniu należy sprawdzić, czy pliki `.pth` w katalogach `src/reports/` zawierają pełne wagi modeli, a nie jedynie wskaźniki Git LFS. Jeśli to ustawienie GitHuba nie jest aktywne, należy skorzystać z metody Git i Git LFS.

### Instalacja bibliotek (Windows PowerShell)

1. Otwórz terminal w głównym katalogu projektu.

2. Utwórz środowisko wirtualne:

   ```powershell
   py -3.11 -m venv .venv
   ```

3. Zainstaluj wymagane biblioteki:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

Plik `requirements.txt` zawiera adres repozytorium pakietów PyTorch dla CUDA 12.1, dlatego nie trzeba instalować tych pakietów oddzielnie.

### Gotowe modele i predykcje

Projekt zawiera checkpointy trzech wytrenowanych modeli:

- ResNet18;
- ResNet50;
- ResNet152.

W katalogu `src/dataset_predictions/` znajdują się również przygotowane wyniki klasyfikacji dla zbiorów walidacyjnego i testowego:

- `resnet18_val.json` i `resnet18_test.json`;
- `resnet50_val.json` i `resnet50_test.json`;
- `resnet152_val.json` i `resnet152_test.json`.

Po umieszczeniu lokalnej kopii WBCBench2026 w katalogu `data/wbcbench/` aplikacja sprawdza zgodność gotowych predykcji z obrazami i odpowiednimi wagami.

Jeżeli wyniki są zgodne, zostają wyświetlone od razu, bez ponownego obliczania predykcji.

Zgodność plików wag sprawdzana jest za pomocą sumy SHA-256 zapisanej w JSON-ach. Dzięki temu przeniesienie projektu na inny komputer nie wymaga ponownego obliczania wyników wyłącznie z powodu zmiany daty modyfikacji checkpointów.

Jeżeli zostanie dodany nowy model, dla którego brakuje predykcji, aplikacja obliczy je automatycznie podczas pierwszego otwarcia odpowiedniego zbioru i zapisze do późniejszego wykorzystania.

### Uruchomienie aplikacji

W głównym katalogu projektu wykonaj:

```powershell
.\.venv\Scripts\python.exe .\src\app.py
```

Następnie otwórz w przeglądarce:

**Laboratorium:** http://127.0.0.1:5000/

**Laboratorium — Przegląd zbioru:** http://127.0.0.1:5000/dataset

**Deweloper:** http://127.0.0.1:5000/developer

Domyślnie aktywnym modelem jest ResNet50, jeśli jego wagi są dostępne. W przypadku braku tego modelu aplikacja może wybrać inny wykryty model.

### Wykorzystanie zbioru WBCBench2026

Aby korzystać z Przeglądu zbioru, należy posiadać lokalnie przygotowaną kopię WBCBench2026 w katalogu `data/wbcbench/`.

Repozytorium nie zawiera oryginalnych obrazów WBCBench2026 ani ich metadanych. Każdy użytkownik musi uzyskać własny dostęp do zbioru zgodnie z zasadami jego autorów.

Aby pobrać i przygotować zbiór danych:

1. Uzyskaj dostęp do zbioru [WBCBench2026 na Hugging Face](https://huggingface.co/datasets/Xin-Tian/wbcbench2026).
2. Wygeneruj token z uprawnieniami do odczytu w [ustawieniach Hugging Face](https://huggingface.co/settings/tokens).
3. Po zainstalowaniu wymaganych bibliotek uruchom skrypt z głównego katalogu projektu:

   ```powershell
   .\.venv\Scripts\python.exe .\src\dataset_download.py
   ```

4. W przypadku braku zapisanego tokenu skrypt poprosi o zalogowanie się do platformy Hugging Face.

Skrypt automatycznie pobiera obrazy w konfiguracji `pristine` i zapisuje je w katalogu `data/wbcbench/`, zachowując podział na `phase1_train`, `phase2_train`, `val` i `test` oraz podkatalogi klas. Podczas treningu łączone są oba podzbiory treningowe.

Skrypt sprawdza również rozłączność pacjentów pomiędzy podzbiorami oraz generuje pliki `dataset_info.json` i `image_metadata.csv`, wykorzystywane odpowiednio w panelu Deweloper i podczas treningu modeli.

Przed uruchomieniem skryptu należy upewnić się, że katalogi `data/wbcbench/` oraz `data/wbcbench_in_progress/` nie istnieją. Zabezpieczenie to zapobiega nadpisaniu wcześniej pobranych danych.

### Uruchomienie treningu

Aby ponownie przeprowadzić trening lub wytrenować dodatkowy model:

1. Uzyskaj dostęp do zbioru WBCBench2026.
2. Pobierz i przygotuj zbiór danych za pomocą skryptu `src/dataset_download.py`, zgodnie z instrukcją w sekcji [Wykorzystanie zbioru WBCBench2026](#wykorzystanie-zbioru-wbcbench2026). Jeżeli dane zostały już przygotowane, pomiń ten krok.
3. Otwórz notatnik `src/training.ipynb`.
4. Ustaw parametr `MODEL_NAME`, wybierając jedną z obsługiwanych architektur: `resnet18`, `resnet34`, `resnet50`, `resnet101` lub `resnet152`.
5. Uruchom wszystkie komórki notatnika, obejmujące trening, walidację, test i zapisywanie wyników.

Możliwe jest również ponowne trenowanie tej samej architektury pod inną nazwą, np. `MODEL_NAME = "resnet50_v2"`. Pozwala to zapisać osobny eksperyment bez nadpisywania poprzedniego.

Notatnik powinien być wykonywany z katalogu `src/`, aby ścieżki danych i raportów były poprawne.

Po zakończeniu treningu i zapisaniu plików wag oraz raportu testowego nowy model zostaje automatycznie wykryty przez aplikację. Nie jest wymagane ręczne dodawanie modelu do kodu Flask.

---

## Struktura projektu

```text
.
├── data/                             # Katalog tworzony podczas pobierania danych
│   └── wbcbench/                     # Lokalny zbiór, niedołączony do repozytorium
│       ├── phase1_train/             # Pierwsza faza danych treningowych
│       ├── phase2_train/             # Druga faza danych treningowych
│       ├── val/                      # Walidacja (phase2_eval)
│       ├── test/                     # Test końcowy (phase2_test)
│       ├── dataset_info.json         # Informacje o zbiorze i liczebnościach klas
│       └── image_metadata.csv        # Metadane obrazów, w tym patient_hash
│
├── src/
│   ├── app.py                        # Serwer Flask i obsługa klasyfikacji
│   ├── dataset_download.py           # Pobieranie i przygotowanie zbioru danych
│   ├── training.ipynb                # Trening i ewaluacja modeli
│   ├── history.json                  # Historia przeprowadzonych analiz
│   ├── model_settings.json           # Ustawienia aktywnego modelu
│   ├── dataset_predictions/          # Gotowe predykcje walidacyjne i testowe
│   │   ├── resnet18_val.json
│   │   ├── resnet18_test.json
│   │   ├── resnet50_val.json
│   │   ├── resnet50_test.json
│   │   ├── resnet152_val.json
│   │   └── resnet152_test.json
│   │
│   ├── reports/
│   │   ├── resnet18/                 # Raporty i checkpoint ResNet18
│   │   ├── resnet50/                 # Raporty i checkpoint ResNet50
│   │   ├── resnet152/                # Raporty i checkpoint ResNet152
│   │   └── ...                       # Nowe modele po ich treningu
│   │
│   ├── static/
│   │   ├── uploads/                  # Obrazy przesłane przez użytkownika
│   │   ├── style.css                 # Style interfejsu
│   │   └── script.js                 # Obsługa interfejsu w JavaScript
│   │
│   └── templates/
│       ├── laboratory.html           # Panel laboratorium
│       └── developer.html            # Panel dewelopera
│
├── screenshots/
│   ├── interfejs_laboratorium_wynik.png
│   ├── interfejs_laboratorium_historia.png
│   ├── widok_przeglad_zbioru.png
│   ├── interfejs_deweloper_ewaluacja.png
│   ├── interfejs_deweloper_macierz_pomylek.png
│   ├── interfejs_deweloper_porownanie.png
│   └── interfejs_deweloper_rozklad_klas.png
│
├── .gitignore                         # Pliki wykluczone z repozytorium
├── .gitattributes                     # Konfiguracja Git LFS
├── README.md                          # Dokumentacja projektu
└── requirements.txt                   # Wymagane biblioteki
```

### Przykładowa zawartość folderu raportów

```text
src/reports/resnet50/
├── best_resnet50_wbc.pth
├── training_params.json
├── training_history.json
├── validation_metrics.json
├── test_metrics.json
├── loss.png
├── f1.png
├── confusion_matrix_validation.png
└── confusion_matrix_test.png
```

---

## Wykorzystane technologie

| Obszar | Technologie |
|---|---|
| Język programowania | Python 3.11 |
| Backend | Flask, Jinja2 |
| Deep Learning | PyTorch, Torchvision |
| Architektury sieci | ResNet18, ResNet50, ResNet152 (wytrenowane i ocenione); dodatkowo obsługiwane ResNet34 i ResNet101 |
| Przetwarzanie obrazów | Pillow, torchvision.transforms |
| Pobieranie danych | Hugging Face Datasets, huggingface_hub |
| Analiza danych | NumPy, scikit-learn |
| Wizualizacja | Matplotlib, Seaborn |
| Frontend | HTML5, CSS3, JavaScript |
| Środowisko eksperymentalne | Jupyter Notebook |
| Przyspieszenie obliczeń | NVIDIA CUDA, AMP |
| Kontrola wersji | Git, GitHub, Git LFS |

---
