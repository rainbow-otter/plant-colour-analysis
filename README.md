# Plant Color Analysis

Aplikacja do automatycznej analizy zdjęć roślin: wykrywa próbnik kolorów (color
chart) na zdjęciu, normalizuje kolory całego zdjęcia względem niego, wycina
roślinę z tła, liczy statystyki kolorów (RGB, LAB) i powierzchnię rośliny —
zarówno w pikselach, jak i w centymetrach (na podstawie fizycznego rozmiaru
próbnika). Do powierzchni podaje też **niepewność pomiaru** (skala, segmentacja,
wysokość rośliny nad płaszczyzną próbnika). Wyniki trafiają do `data.csv` oraz
obrazów PNG/JPG.

Projekt powstał jako część pracy inżynierskiej *Aplikacja do automatycznej
analizy fenotypowej roślin z modułem normalizacji barw i segmentacji obrazu*
(Politechnika Wrocławska).

Dostępna jest zarówno jako aplikacja z GUI (desktopowa, po spakowaniu), jak i
jako narzędzie CLI do uruchamiania wsadowego/skryptowego.

## Spis treści

- [Szybki start](#szybki-start)
- [Struktura projektu](#struktura-projektu)
- [Interfejs GUI](#interfejs-gui)
- [Plik konfiguracyjny `config.yaml`](#plik-konfiguracyjny-configyaml)
- [Niepewność pomiaru powierzchni](#niepewność-pomiaru-powierzchni)
- [Uruchamianie z terminala (CLI)](#uruchamianie-z-terminala-cli)
- [Testy](#testy)
- [Wprowadzanie zmian w kodzie](#wprowadzanie-zmian-w-kodzie)
- [Budowanie aplikacji desktopowej (macOS / Windows)](#budowanie-aplikacji-desktopowej-macos--windows)
- [Rozwiązywanie problemów](#rozwiązywanie-problemów)

## Szybki start

Wymagany jest Python 3.10 lub nowszy (rozwijane na 3.13).

```bash
git clone https://github.com/rainbow-otter/plant-colour-analysis.git
cd plant-colour-analysis
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 gui.py
```

## Struktura projektu

```
main.py                    # PlantColorAnalyzer — jeden pipeline używany i przez CLI, i przez GUI
gui.py                     # aplikacja GUI (CustomTkinter)
config.yaml                # domyślna konfiguracja / szablon

src/                       # logika przetwarzania (bez zależności od GUI)
  loader.py                 # wczytywanie i walidacja zdjęć wejściowych
  color_chart.py            # wykrywanie próbnika kolorów i odczyt jego pól
  normalization.py           # dopasowanie i zastosowanie macierzy korekcji kolorów (CCM)
  segmentation.py            # wycinanie rośliny z tła
  analysis.py                # statystyki kolorów (RGB, LAB)
  scale.py                   # przeliczanie px -> cm na podstawie rozmiaru próbnika
  uncertainty.py             # niepewność wyznaczenia powierzchni rośliny (GUM)
  exporter.py                # zapis obrazów, data.csv, logu przetwarzania
  app_paths.py                # lokalizacja zapisywalnego configu w spakowanej aplikacji

ui/                        # elementy GUI, które nie pasują do jednego pliku gui.py
  chart_editor.py            # wizualny, klikalny edytor układu próbnika kolorów
  platform_utils.py          # otwieranie plików/folderów w systemowym eksploratorze (macOS/Windows/Linux)

packaging/                 # wszystko potrzebne do zbudowania aplikacji desktopowej
  plant_analysis.spec        # spec PyInstallera
  build_mac.sh / build_win.bat  # skrypty budujące (uruchamiane każdy na swoim OS-ie)
  generate_icon.py            # generuje ikonkę aplikacji (.icns/.ico/.png)
  app_icon.icns / app_icon.ico / icon_source.png  # wygenerowana ikonka (placeholder)
  requirements-build.txt      # zależności potrzebne tylko do budowania (PyInstaller)

tests/                     # testy pytest — po jednym pliku na moduł z src/, plus
                            # test_integration.py (cały pipeline na syntetycznym zdjęciu)
  conftest.py                 # współdzielone fixtures, m.in. generator syntetycznego zdjęcia z próbnikiem

requirements.txt           # zależności aplikacji (do uruchamiania, nie do budowania)
requirements-dev.txt        # + pytest/pytest-cov, tylko do uruchamiania testów
pytest.ini
.gitignore
```

Zasada, która przenika cały projekt: **`main.py`'s `PlantColorAnalyzer` to jedyny
pipeline przetwarzania** — i CLI (`main()`), i GUI (`gui.py`) go używają wprost,
zamiast mieć każde swoją kopię logiki. Dzięki temu wyniki z GUI i z CLI zawsze
się zgadzają.

## Interfejs GUI

Cztery zakładki:

1. **Podstawowe** — folder ze zdjęciami, folder wyników, korekcja kolorów
   włącz/wyłącz, tryb debug (zapisuje obrazy pośrednie: wykryty próbnik, maskę
   segmentacji).
2. **Wzorzec kolorów** — wizualna siatka reprezentująca próbnik kolorów użyty
   na Twoich zdjęciach. Kliknięcie pola pozwala ustawić jego etykietę, kolor
   referencyjny i (opcjonalnie) oznaczyć je jako biały punkt odniesienia do
   balansu bieli. Przyciski +/− wiersz/kolumna zmieniają rozmiar siatki.
   Niżej: kalibracja skali (rozmiar fizyczny próbnika w cm, tryb
   automatyczny/ręczny, narzędzie do zmierzenia skali z przykładowego zdjęcia).
3. **Konfiguracja** — **checklista kolumn zapisywanych do `data.csv`** jest
   zawsze widoczna (to najczęstsza rzecz do zmiany). Wszystko inne — wzmocnienie
   jasności, minimalna powierzchnia rośliny, format zapisu wyciętej rośliny,
   zapis znormalizowanego zdjęcia (suwaki zakresu zieleni HSV i przycinania dołu
   zdjęcia są w interfejsie, ale obecny algorytm `segment()` ich nie używa) —
   jest schowane pod przyciskiem „⚙️ Pokaż ustawienia zaawansowane”, żeby nie
   przytłaczać widoku na co dzień; kliknięcie go rozwija te suwaki/przełączniki,
   kolejne kliknięcie („⚙️ Ukryj ustawienia zaawansowane”) chowa je z powrotem.
   Przycisk „Zapisz konfigurację” zapisuje całość (widoczne i schowane
   ustawienia) do pliku, niezależnie od tego, czy sekcja zaawansowana jest akurat
   rozwinięta (nadpisując komentarze w YAML — to świadomy kompromis). Jeszcze
   bardziej techniczne/ryzykowne ustawienia (progi detekcji próbnika,
   `ridge_alpha`, morfologia segmentacji) nie mają tu dedykowanych widgetów —
   edytuje się je przez przycisk „Otwórz w edytorze”, który otwiera
   `config.yaml` w domyślnym edytorze systemowym.
4. **Wyniki** — log przetwarzania, przyciski do otwarcia folderu wyników i
   `data.csv`.

## Plik konfiguracyjny `config.yaml`

Kluczowe sekcje (pełny, skomentowany przykład jest w samym pliku):

- `input_folder` / `output_folder` — ścieżki (nadpisywane przez pola w GUI
  albo flagi `--input`/`--output` w CLI).
- `color_chart` — układ siatki próbnika (`grid_rows`/`grid_cols`), lista
  `patches` (które pole ma jaki oczekiwany kolor — **to musi odpowiadać
  Twojemu fizycznemu próbnikowi**, inaczej korekcja kolorów będzie zła; edytuj
  to w zakładce „Wzorzec kolorów”), `chart_size_cm` (fizyczny bok kwadratu w
  cm) i `detection` (progi HSV używane do znalezienia próbnika na zdjęciu —
  patrz [Rozwiązywanie problemów](#rozwiązywanie-problemów)).
- `scale` — `mode: auto` (skala liczona z wykrytego próbnika per zdjęcie) albo
  `manual` (stała wartość `manual_cm_per_pixel`).
- `normalization` — włącznik korekcji kolorów, wzmocnienie jasności,
  `ridge_alpha` (stabilizacja dopasowania macierzy korekcji).
- `segmentation` — minimalna powierzchnia rośliny (`min_area`) oraz progi
  decydujące, czy piksel jest rośliną, czy glebą: `chroma_min` (domyślnie 22),
  `saturation_min` (45) i `value_min` (40). Piksel jest uznawany za roślinę,
  gdy ma chromę LAB ≥ `chroma_min` **lub** nasycenie HSV ≥ `saturation_min` oraz
  jasność ≥ `value_min`. Zmiana tych progów pozwala badać wrażliwość wyniku na
  parametry segmentacji. Pola `method`, `hsv_green`, `morphology` i
  `exclude_bottom_percent` są w pliku, ale `segment()` ich obecnie nie czyta.
- `uncertainty` — parametry szacowania niepewności powierzchni (opisane niżej).
- `output` — tryb debug, format zapisu wyciętej rośliny, oraz
  `csv_columns` (które kolumny i w jakiej kolejności trafiają do `data.csv` —
  pełna lista dostępnych kolumn: `src/exporter.py:AVAILABLE_CSV_COLUMNS`).
- `processing` — opcje dotyczące samego uruchomienia z CLI (pasek postępu).

## Niepewność pomiaru powierzchni

Powierzchnia rośliny to `A = N · s²`, gdzie `N` to liczba pikseli maski, a `s`
to skala (cm na piksel) wyznaczona z próbnika. Niepewność jest liczona wg
przewodnika GUM jako złożenie trzech niezależnych składników:

1. **skala** — błąd wykrycia krawędzi próbnika (`chart_edge_px`) i tolerancja
   jego wymiaru (`chart_tolerance_cm`); skala wchodzi do wzoru w kwadracie,
2. **segmentacja** — stała względna niepewność `segmentation_rel_u`
   (3,7%), oszacowana przez porównanie z niezależną segmentacją referencyjną,
3. **wysokość rośliny** — próbnik leży na stole, a liście są wyżej, więc pole
   zmierzone w płaszczyźnie próbnika jest zawyżone o `(D / (D − h))²`
   (`D` — odległość aparatu, `h` — wysokość liści nad próbnikiem). Poprawka jest
   stosowana, gdy w `config.yaml` podano `camera_distance_cm` i `object_height_cm`
   (ustaw `null`, żeby ją wyłączyć).

Niepewność rozszerzona to `U = k · u_c` (domyślnie `k = 2`, około 95%). W
`data.csv` trafiają kolumny `plant_area_cm2_corrected`, `plant_area_u_cm2`,
`plant_area_U_cm2` i `plant_area_U_rel_pct`. Do porównań statystycznych między
grupami roślin używaj pola po poprawce na wysokość (`plant_area_cm2_corrected`);
niepewność pomiaru jest wspólna dla zdjęć i nie zastępuje rozrzutu między
roślinami.

## Uruchamianie z terminala (CLI)

```bash
python3 main.py --config config.yaml
python3 main.py --input ./zdjecia --output ./wyniki --debug
python3 main.py --no-progress
```

CLI używa dokładnie tego samego `PlantColorAnalyzer` co GUI — różni się tylko
sposobem podania configu (plik zamiast widgetów) i tym, że wynik idzie na
`stdout`/pasek postępu zamiast do okna logu.

## Testy

Testy używają [pytest](https://docs.pytest.org/). Żyją w `tests/` i pokrywają
każdy moduł w `src/` z osobna (testy jednostkowe) oraz cały pipeline na raz
(`tests/test_integration.py` — uruchamia prawdziwy `PlantColorAnalyzer` na
syntetycznym zdjęciu z próbnikiem kolorów i rośliną, sprawdzając że `data.csv`
i pliki wynikowe powstają poprawnie od początku do końca). Te syntetyczne
zdjęcia nie są generowane na nowo przy każdym uruchomieniu testów — to dwa
stałe pliki PNG w `tests/fixtures/`, wygenerowane raz przez
`tests/fixtures/generate_fixtures.py` i zacommitowane do repozytorium. Jeśli
zmienisz układ próbnika w `config.yaml` (`color_chart`), uruchom ten skrypt
ponownie, żeby odświeżyć oba pliki:

```bash
python tests/fixtures/generate_fixtures.py
```

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                              # cały zestaw testów
pytest tests/test_loader.py         # tylko jeden plik
pytest --cov=src --cov=main --cov-report=term-missing   # z pokryciem kodu
```

Żaden test nie zapisuje nic do prawdziwych folderów użytkownika — wszystkie
pliki wejściowe/wyjściowe lądują w tymczasowych katalogach pytest (`tmp_path`),
a testy `src/app_paths.py` dodatkowo podmieniają `Path.home()`, żeby nie
dotykać prawdziwego `~/Library/Application Support` / `%APPDATA%`.

Przy dodawaniu nowej funkcjonalności do `src/` warto dopisać test w
odpowiednim `tests/test_<moduł>.py` obok, a przy zmianie czegoś w głównym
przebiegu przetwarzania (`main.py`) — rozważyć, czy `tests/test_integration.py`
też powinien dostać nowy przypadek.

## Wprowadzanie zmian w kodzie

### Zmiany w wyglądzie / designie GUI

GUI jest zbudowane na [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)
(`gui.py`). Rzeczy, które prawdopodobnie chcesz zmienić:

- **Motyw kolorystyczny / jasny-ciemny tryb** — na samej górze `gui.py`:
  ```python
  ctk.set_appearance_mode("system")       # "system" / "light" / "dark"
  ctk.set_default_color_theme("green")    # "blue" / "green" / "dark-blue"
  ```
- **Układ zakładek** — `PlantAnalysisGUI._build_ui()` woła
  `self._build_basic_tab(...)`, `_build_chart_tab(...)`, `_build_config_tab(...)`,
  `_build_results_tab(...)` — każda to osobna metoda niżej w tym samym pliku.
  **Uwaga**: te metody układają widgety w gridzie Tkintera ręcznie numerując
  wiersze — jeśli dodajesz nowy widget do istniejącej zakładki, sprawdź, że
  numer wiersza, który mu nadajesz, nie koliduje z czymś innym w tej samej
  kolumnie (to źródło jednego z wcześniejszych bugów w tym projekcie: dwa
  widgety w tym samym `grid(row=..., column=...)` nakładają się na siebie i
  jeden potrafi całkowicie zasłonić drugi).
- **Wizualny edytor próbnika kolorów** — osobny plik, `ui/chart_editor.py`
  (`ChartGridEditor` — sama siatka, `PatchEditDialog` — okienko edycji
  pojedynczego pola). Rysowany na zwykłym `tkinter.Canvas` osadzonym w
  ramce CustomTkinter (CustomTkinter nie ma własnego widgetu canvas).
- **Ikonka aplikacji** — wygenerowana programistycznie (Pillow) w
  `packaging/generate_icon.py`. Żeby podmienić na własne logo: albo podmień
  bezpośrednio pliki `packaging/app_icon.icns` i `packaging/app_icon.ico`
  własną grafiką (zachowując te same nazwy plików), albo zmień rysowanie w
  `generate_icon.py` i uruchom go ponownie
  (`python3 packaging/generate_icon.py`).

### Zmiany w logice przetwarzania

Cała logika przetwarzania obrazu jest w `src/` i nie zależy od GUI — można ją
testować i uruchamiać niezależnie (patrz przykłady w sekcji CLI). Każdy plik w
`src/` ma jedną odpowiedzialność (patrz [Struktura projektu](#struktura-projektu)).
Jeśli zmieniasz coś w `src/segmentation.py` albo `src/color_chart.py`, warto
włączyć `debug: true` (albo `--debug` w CLI) — zapisuje wtedy obrazy pośrednie
(`debug/*_chart_detected.jpg`, `debug/*_mask.jpg`) w folderze wyników, co bardzo
ułatwia zobaczenie, co dokładnie algorytm „widzi”.

### Dodawanie nowej kolumny do `data.csv`

1. Dodaj wartość do `data_record` w `main.py:_export_results`.
2. Dodaj wpis `(klucz, polska_etykieta, domyślnie_wlaczone)` do
   `AVAILABLE_CSV_COLUMNS` w `src/exporter.py` — to jedyne miejsce, z którego
   korzysta zarówno zapis CSV, jak i checklista w GUI.

## Budowanie aplikacji desktopowej (macOS / Windows)

Budowane osobno na każdym systemie — [PyInstaller nie kompiluje
krzyżowo](https://pyinstaller.org/en/stable/usage.html#supporting-multiple-platforms)
(nie da się zbudować `.exe` na Macu ani `.app` na Windowsie).

### macOS

```bash
packaging/build_mac.sh
```

Wynik: `dist/PlantColorAnalysis.app`. Uruchom dwuklikiem albo `open
dist/PlantColorAnalysis.app`.

### Windows

```
packaging\build_win.bat
```

Wynik: `dist\PlantColorAnalysis\PlantColorAnalysis.exe`. Uruchom dwuklikiem
albo utwórz do niego skrót na pulpicie.

### Co robią te skrypty

1. Sprawdzają, że istnieje `.venv` (jeśli nie — instrukcja jak je stworzyć).
2. Instalują `packaging/requirements-build.txt` (czyli PyInstaller — to
   zależność tylko do budowania, celowo osobno od `requirements.txt`).
3. Regenerują ikonkę (`generate_icon.py`).
4. Uruchamiają `pyinstaller packaging/plant_analysis.spec`.

`plant_analysis.spec` dołącza do paczki: domyślny `config.yaml` (jako
tylko-do-odczytu szablon), własną ikonkę oraz assety CustomTkinter (motywy,
fonty — bez tego GUI wyglądałoby źle albo w ogóle by się nie uruchomiło po
spakowaniu; to częsta pułapka przy pakowaniu aplikacji na CustomTkinter).

### Gdzie spakowana aplikacja trzyma swoje ustawienia

Sam bundle (`.app`/folder z `.exe`) jest tylko-do-odczytu, więc przy
pierwszym uruchomieniu aplikacja kopiuje domyślny `config.yaml` do
zapisywalnego folderu danych użytkownika (`src/app_paths.py`):

- macOS: `~/Library/Application Support/PlantColorAnalysis/config.yaml`
- Windows: `%APPDATA%\PlantColorAnalysis\config.yaml`

Przy tym pierwszym kopiowaniu `input_folder`/`output_folder` są nadpisywane na
bezpieczne, zapisywalne ścieżki w folderze domowym użytkownika (surowe
`./test_data`/`./output` z szablonu nie mają sensu dla aplikacji odpalanej
dwuklikiem — katalog roboczy takiej aplikacji bywa nieprzewidywalny/tylko do
odczytu). Kolejne uruchomienia nie nadpisują już tego pliku — Twoje zmiany
(w tym zapisane przez GUI) zostają.

### Wersjonowanie / zmiana nazwy aplikacji

`APP_NAME` w `packaging/plant_analysis.spec` i `src/app_paths.py` (musi się
zgadzać w obu miejscach — to nazwa folderu z danymi użytkownika i nazwa
bundla). Numer wersji: `CFBundleShortVersionString` w
`plant_analysis.spec` (dotyczy tylko macOS).

## Rozwiązywanie problemów

**„Nie wykryto próbnika kolorów”** — algorytm szuka jasnego,
mało-nasyconego, w miarę prostokątnego obszaru o wysokiej wewnętrznej
zmienności kolorów (`color_chart.detection.hsv_white`). Jeśli tło zdjęcia jest
jasne/szare (a nie wyraźnie ciemniejsze od próbnika) albo oświetlenie jest
nierówne (np. jasne okno w kadrze), tło może zlewać się z próbnikiem w jeden
duży, nie-prostokątny kształt, który zostaje odrzucony. Rozwiązanie: podnieś
`v_min` w `color_chart.detection.hsv_white` (domyślnie 180) — im wyższa
wartość, tym bardziej restrykcyjnie „jasny” musi być piksel, żeby się
zakwalifikować. Włącz `debug: true`, żeby zobaczyć maskę i dobrać wartość.

**Zła korekcja kolorów / powierzchnia rośliny drastycznie za duża** — to
zwykle jeden i ten sam problem: układ pól w `color_chart.patches` nie
odpowiada fizycznemu próbnikowi na Twoich zdjęciach (np. pole „red” w
configu mierzy zupełnie inny kolor niż czerwień na Twoim próbniku). Błędne
dopasowanie macierzy korekcji kolorów potrafi tak zniekształcić kolory
całego zdjęcia, że segmentacja zaczyna łapać jako „roślinę” duże fragmenty
tła. Napraw układ pól w zakładce „Wzorzec kolorów”.

**Segmentacja łapie odblaski/poświatę (np. okno) jako roślinę** — filtr w
`src/segmentation.py:_filter_components` odrzuca obiekty, które są albo
prawie idealnie prostokątne, albo jednocześnie jasne i mało nasycone (typowa
sygnatura odblasku). Jeśli mimo to coś przecieka, sprawdź w `debug/*_mask.jpg`
i rozważ dostrojenie progów w tej metodzie albo `chroma_min` / `saturation_min` w `config.yaml`.

**Błąd zapisu / „Read-only file system”** — folder wynikowy musi być
zapisywalny. GUI sprawdza to przed startem analizy i pokazuje czytelny
komunikat zamiast się wywalać — jeśli mimo to się to zdarzy, zmień folder
wynikowy na coś w swoim folderze domowym.

## Licencja

Repozytorium jest na razie prywatne i nie ma jeszcze licencji.
