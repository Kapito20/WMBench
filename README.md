# WMBench

Środowisko do porównywania metod cyfrowego znakowania wodnego obrazów. Wykonuje osadzanie, ataki, ekstrakcję i ocenę (PSNR, SSIM, BER, NCC, FPR, weryfikacja podpisu tekstowego, czasy) na obrazach 512x512. Wyniki trafiają do `results.csv` sesji i do raportu PDF. Ten sam silnik (`core/engine.py`) obsługują GUI (Streamlit) i CLI (Typer); każdy etap (`embed`, `attack`, `extract`) można uruchomić osobno w obu interfejsach.

## Instalacja

Wymagany jest Python 3.12. Polecenia uruchamiaj z katalogu głównego wydania.

```bash
python3.12 -m venv .venv              # Windows: py -3.12 -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Na Ubuntu moduły `venv` i `tkinter` (okna wyboru plików w GUI) są osobnymi pakietami systemowymi, więc przed utworzeniem `.venv` uruchom `sudo apt install python3.12-venv python3-tk`. Brakujący `python3-tk` GUI próbuje też doinstalować samo przy pierwszym oknie wyboru pliku (`apt-get` przez `sudo` bez hasła albo okno hasła `pkexec`); jeśli to się nie uda, wyświetla polecenie instalacji.

Ataki DL działają na CPU; na GPU NVIDIA zainstaluj `torch` z obsługą CUDA zgodnie z instrukcją pytorch.org. Jeśli konsola Windows zgłasza `UnicodeEncodeError`, ustaw `PYTHONUTF8=1`.

## Zawartość

```text
WMBench/
├── core/            silnik: etapy potoku, obrazy 512x512, ładunek, ataki, metryki, sesje, raport PDF
│   └── checkpoints/ wagi ataków DL (dl_regen, dl_adv)
├── plugins/         kontrakt base_plugin.py, szablon plugin_template.py, 6 wtyczek bazowych
├── gui/             interfejs graficzny (7 zakładek, wyłącznie localhost)
├── cli/             interfejs wiersza poleceń
├── src/             domyślny obraz nośny example.png i logo logo.png
├── docs/            opisy 8 algorytmów: teoria, pseudokod, decyzje, ocena na 100 obrazach (spis: docs/README.md);
│                    Opracowanie_autorskiego_algorytmu.md: uzasadnienie zmian w rodzinie DWT
└── workspace/       stan aplikacji: datasets/, payloads/, plugins/, presets/, uploads/, current/, previous/, saved/, logs/
```

## Algorytmy

| Klucz | Nazwa | Domena | Ślepa | Źródło |
|---|---|---|---|---|
| `lsb` | LSB (punkt odniesienia, kruchy) | przestrzenna | tak | Bamatraf i in., ICCAIE 2010 |
| `dct` | DCT-RDH | DCT | tak | Chang i in., Information Sciences 2007 |
| `dwt` | DWT | DWT | tak | Kundur, Hatzinakos, ICASSP 1998 |
| `dwt_dct` | DWT-DCT | DWT-DCT | nie | Singh, Multimedia Tools and Applications 2017 |
| `dwt_svd` | CCQ-SVD (wtyczka użytkownika, wariant projektowy) | DWT-SVD | tak | własne, na podstawie: Lai, Tsai, IEEE Trans. Instrum. Meas. 2010 |
| `dct_stdm` | DCT-STDM | DCT | tak | Chen, Wornell, IEEE Trans. Inf. Theory 2001 |
| `cocoa` | COCOA (wtyczka użytkownika, znak widoczny) | DWT | nie | Tsai, JVCIR 2009 |
| `nblind_dwt_svd` | nBLIND-DWT-SVD (wariant najbliższy artykułowi) | DWT-SVD | nie | własne |


Wtyczki bazowe leżą w `plugins/`, wtyczki użytkownika w `workspace/plugins/`. Docstring każdej wtyczki opisuje mapowanie pseudokodu artykułu na metody, kalibrację siły i odstępstwa od artykułu, a pełny opis z pseudokodem i wynikami zawiera katalog `docs/` (plik na algorytm). Rodzina DWT-SVD ma w zestawie dwie wersje: projektową CCQ-SVD (`dwt_svd`) i najbliższą artykułowi Jane i in. (`nblind_dwt_svd`); różnice opisują `docs/10_nBLIND_DWT_SVD.md` i `docs/Opracowanie_autorskiego_algorytmu.md`. COCOA osadza znak widoczny, więc jej BER nie jest porównywalny z metodami niewidocznymi. Wtyczki nieślepe odczytują znak z udziałem oryginalnego nośnika.

Profile ładunku: **A** – 1024 bity (logo binarne 32x32), **B** – 4096 bitów (logo binarne 64x64). Ładunek pochodzi z logo (`--payload logo`), z generatora bitów z ziarnem (`--payload random --seed 42`) albo z podpisu tekstowego (`--payload signature --text "<tekst>"`): pierwsze `L ∈ {32, 64, 128, 256}` bitów SHA3-256 tekstu (Unicode NFC, `--signature-bits`, domyślnie 64) powtórzone `r = N / L` razy na nośniku profilu i dekodowane głosowaniem większościowym. Podpis jest potwierdzony, gdy odległość Hamminga po głosowaniu nie przekracza progu dwumianowego `τ_L` (6/19/46/102 bity dla `L` = 32/64/128/256), a odczytany dokładnie przy odległości 0. Wtyczki w skali szarości dostają kanał Y obrazu (pomost YCbCr), a obraz ze znakiem powstaje po scaleniu Y' z kanałami Cb i Cr.

## Ataki

| Atak | Parametry (domyślnie) |
|---|---|
| `jpeg` | `quality` 1–100 (75) |
| `gaussian_noise` | `sigma` 0–50 (5), `seed` |
| `salt_pepper` | `amount` 0–1 (0,01), `seed` |
| `gaussian_blur` | `kernel` nieparzysty 1–31 (3) |
| `median` | `kernel` nieparzysty 1–31 (3) |
| `rotation` | `angle` −180…180 (5), `oracle_resync` |
| `scaling` | `factor` 0,1–2 (0,5) |
| `cropping` | `fraction` 0–1 (0,1) albo obszar `x`, `y`, `width`, `height`; `oracle_resync` |
| `dl_regen` | `quality` 1–8 (3) – regeneracja kodekiem bmshj2018-factorized |
| `dl_adv` | `epsilon` 0–8 (4) – perturbacja luminancji wyuczonego generatora z budżetem L∞ |

Parametry podaje się po dwukropku (`jpeg:quality=50`), kaskadę łączy się znakiem `+` (`gaussian_noise:sigma=5+median`), a zakres wartości zapisuje jako `start..stop..step` (`jpeg:quality=10..90..10`). Ataki DL wymagają `torch`; osiem ataków klasycznych działa bez niego.

## GUI

```bash
python -m streamlit run gui/app.py     # http://localhost:8501
```

| Zakładka | Rola | Odpowiednik w CLI |
|---|---|---|
| Menu | założenia protokołu, wtyczki, metryki | `plugins` |
| Osadzanie | nowa analiza: nośniki, ładunek (logo, bity losowe, podpis tekstowy) i obrazy ze znakiem | `embed`, `import`, `logo` |
| Atak | ataki i kaskady na obrazach ze znakiem albo na pliku własnym | `attack`, `attack --file … --output …` |
| Ekstrakcja | odczyt znaku z oceną, weryfikacja podpisu w pliku własnym i raport PDF | `extract`, `extract --file … --output …`, `report --pdf` |
| Lab | planer analiz: analiza pojedyncza, porównanie algorytmów, przebiegi parametru ataku i wtyczki, plan FPR; wczytanie presetu | `run`, `benchmark`, `benchmark --fpr`, `fpr`, `preset list`, `preset run` |
| Analiza | scenariusze wyników, weryfikacja podpisu, raport zbiorczy, zestawienie dwóch sesji | `report`, `report --pdf`, `report --compare` |
| Sesja | stan, zapis, przywracanie, eksport i usuwanie sesji; zapis i usuwanie presetów | `session status`, `save`, `restore`, `export`, `delete`, `clear`, `list`, `preset save`, `preset delete` |

## CLI

```bash
python -m cli.cli_app --help
python -m cli.cli_app plugins          # wtyczki i ich parametry
```

Przykład potoku etap po etapie (każda komenda przetwarza cały katalog etapu poprzedniego w `workspace/current/`):

```bash
python -m cli.cli_app embed src/example.png -p dct -p dwt_dct:alpha=0.3 --logo src/logo.png
python -m cli.cli_app attack -a jpeg:quality=50 -a "gaussian_noise:sigma=5+median"
python -m cli.cli_app extract
python -m cli.cli_app report
python -m cli.cli_app session save przyklad
```

Te same etapy jedną komendą oraz badanie statystyczne folderu z planem FPR:

```bash
python -m cli.cli_app run src/example.png -p dct -p dwt_dct:alpha=0.3 --logo src/logo.png -a jpeg:quality=50
python -m cli.cli_app benchmark workspace/datasets/bows2_100 -p lsb -p dct -p dwt -p dwt_dct -p dwt_svd -a jpeg -a gaussian_noise -a median --payload random --seed 42 --fpr
python -m cli.cli_app report --pdf raport.pdf
```

Podpis tekstowy SHA3 (64 bity, 16 kopii na nośniku profilu A) i jego weryfikacja w pliku własnym:

```bash
python -m cli.cli_app run src/example.png -p dwt_svd --payload signature --text "WMBench 2026" -a jpeg
python -m cli.cli_app extract --file obraz.png -p dwt_svd --profile A --text "WMBench 2026" --output wynik/
```

Presety analizy (`workspace/presets/<nazwa>.json`) zapisują pełny plan: źródło, profil, ładunek, wtyczki i ataki z zakresami:

```bash
python -m cli.cli_app preset list
python -m cli.cli_app preset run proj_b_bows100_A_fpr_dwtdct-dwtsvd-nblind_rand42
```

## Gotowe sesje

Wydanie zawiera 6 policzonych sesji (zakładki Analiza i Sesja albo `python -m cli.cli_app session list`) i presety o tych samych nazwach. Wszystkie używają 100 obrazów `bows2_100`; ataki: 8 klasycznych z parametrami domyślnymi, `dl_regen` 3 i `dl_adv` ε = 4.

| Sesja i preset | Zawartość | Wiersze |
|---|---|---|
| `proj_a_bows100_A_compare_lit7_logo` | wariant a: 7 algorytmów z literatury (bez `nblind_dwt_svd`), Profil A, logo | 7700 |
| `proj_a_bows100_B_compare_lit7_logo` | wariant a, Profil B, logo `src/logo.png` | 7700 |
| `proj_a_bows100_A_fpr_lit7_rand42` | wariant a: fałszywe alarmy, ładunek losowy (ziarno 42) | 700 |
| `proj_b_bows100_A_compare_dwtdct-dwtsvd-nblind_logo` | wariant b: DWT-DCT, CCQ-SVD (projektowy), nBLIND-DWT-SVD, Profil A, logo | 3300 |
| `proj_b_bows100_B_compare_dwtdct-dwtsvd-nblind_logo` | wariant b, Profil B | 3300 |
| `proj_b_bows100_A_fpr_dwtdct-dwtsvd-nblind_rand42` | wariant b: fałszywe alarmy | 300 |

DWT-DCT weszła do wariantu b jako algorytm o najniższym średnim BER po 8 atakach klasycznych wśród metod niewidocznych wariantu a (0,156 w Profilu A; COCOA ma 0,076, ale znak widoczny). W Profilu A nBLIND-DWT-SVD osiąga 0,149 przy PSNR niższym o ok. 3 dB; różnica względem DWT-DCT jest mała i niejednoznaczna (niższy BER na 49 ze 100 obrazów), a w Profilu B DWT-DCT jest lepsza (0,176 wobec 0,192). Algorytmy wariantu b różnią się typem ekstrakcji: DWT-DCT i nBLIND-DWT-SVD korzystają z oryginału, CCQ-SVD jest ślepa.

Odtworzenie (łącznie ok. 48 min z atakami DL na GPU RTX 3050, 10 GB) – nowa analiza przenosi `current/` do `previous/`:

```bash
for name in proj_a_bows100_A_compare_lit7_logo proj_a_bows100_B_compare_lit7_logo proj_a_bows100_A_fpr_lit7_rand42 \
            proj_b_bows100_A_compare_dwtdct-dwtsvd-nblind_logo proj_b_bows100_B_compare_dwtdct-dwtsvd-nblind_logo \
            proj_b_bows100_A_fpr_dwtdct-dwtsvd-nblind_rand42; do
  python -m cli.cli_app preset run "$name"
  python -m cli.cli_app session save "$name" --overwrite
  python -m cli.cli_app report --session "$name" --pdf "$name.pdf"
done
```

## Sesja robocza

Nowa analiza przenosi bieżącą sesję z `workspace/current/` do `workspace/previous/`. Sesja zawiera katalogi `0_cover/`, `1_embedded/`, `2_attacked/` i `3_extracted/`, plik `manifest.json` (parametry i środowisko), `results.csv` (wiersz na obraz × wtyczka × atak), po planie FPR – `fpr_results.csv`, a w trybie ładunku `signature` – `signature_results.csv` (weryfikacja podpisu na obrazach ze znakiem i fałszywa weryfikacja na obrazach bez znaku). Sesje zapisane trafiają do `workspace/saved/<nazwa>/`, presety analizy do `workspace/presets/`, obrazy wczytane z dysku do `workspace/uploads/` (sprowadzone do 512x512), logo do `workspace/payloads/`, a błędy silnika i wtyczek do `workspace/logs/app_errors.jsonl`.

Wydanie zawiera zapisane sesje `proj_*` (sekcja „Gotowe sesje”); `current/` i `previous/` są puste do pierwszej analizy.

## Zbiory danych

Zbiory są dołączone jako archiwa ZIP w `workspace/datasets/` i nie należą do repozytorium Git. Przed użyciem rozpakuj je w tym katalogu; aplikacja czyta foldery z obrazami, a nie archiwa.

| Archiwum | Folder po rozpakowaniu | Zawartość |
|---|---|---|
| `classic.zip` | `workspace/datasets/classic/` | 5 obrazów testowych USC-SIPI (splash, mandrill, airplane, sailboat, peppers) |
| `bows2_100.zip` | `workspace/datasets/bows2_100/` | 100 barwnych obrazów BOWS2 512x512 (PPM) – zbiór testowy badań statystycznych: pierwsze 100 nazw pełnego zbioru w porządku leksykograficznym |
| `coco9k.zip` | `workspace/datasets/coco9k/` | 9000 obrazów COCO train2017 – dane treningowe generatora `dl_adv` |

Pełny zbiór BOWS2 (10 000 obrazów), z którego pochodzą `bows2_100` oraz pozostałe dane generatora `dl_adv`, nie jest dołączony. Źródło: [Reproducible Signal Processing, TU Dresden](https://dud.inf.tu-dresden.de/~westfeld/rsp/rsp.html), archiwa barwne `bows2-1c`, `bows2-2c` i `bows2-3c` (tam z rozszerzeniem `.pnm`).

Obrazy i wagi kodeka CompressAI (`core/checkpoints/bmshj2018-factorized-prior-*.pth.tar`) podlegają licencjom ich źródeł. Wagi są sprawdzane sumą SHA-256 przy pierwszym ładowaniu.

## Własny algorytm

Kontrakt wtyczki opisuje `plugins/base_plugin.py`, a szablonem jest `plugins/plugin_template.py`. Wersja prezentacyjna nie zawiera skryptów weryfikacji wtyczek, więc nie przyjmuje nowych algorytmów: przyciski „Załaduj swój algorytm” i „Usuń” (na kafelkach wtyczek) w zakładce Menu są ukryte, a komenda `import --plugin` zgłosi niezaliczoną kontrolę. Wczytywanie własnych wtyczek jest dostępne w pełnej wersji aplikacji.

## Licencja

MIT (`LICENSE`).
