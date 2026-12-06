# XAU/USD M5 – ML research pipeline

**English summary.** A research pipeline that tests whether machine learning can find a tradeable edge in 5-minute gold (XAU/USD) candles.

- Feature engineering (85 causal features), labels based on the outcome of a real trade with spread, slippage and commission.
- LightGBM / XGBoost (CUDA) long/short models and a GPU Transformer (`xau_seqnet.py`) predicting 24 targets at once.
- Walk-forward evaluation over 29 windows (2012–2026), untouched out-of-sample tests, random-entry baselines.
- Every hypothesis was written down before testing (`runs/hypothesis_*.md`); `scripts/causality_check.py` verifies there is no look-ahead bias.
- **Result:** five independent approaches showed no robust, tradeable edge, so the strategy was not traded. Full analysis in `runs/analysis_*.txt`.

Market data is not included (broker export, place it in `data/`). Install with `pip install -r requirements.txt`.

---


## Pliki
- `xau_pipeline.py` – nowy pipeline (features → etykiety = wynik realnej transakcji → LightGBM long/short → walk-forward → jednorazowy OOS).
- `legacy/quantformer_original.py`, `legacy/run_legacy.py` – Twój oryginalny kod, zachowany tylko do odtworzenia problemu.
- `runs/v2/` – wyniki: `wf_grid.csv` (wybór konfiguracji, tylko 2019–03.2026), `summary.json`, `oos_trades.csv`, `oos_monthly.csv`, `final/` (modele + meta).

## Uruchomienie
```
.venv\Scripts\python.exe xau_pipeline.py research --csv C:\Users\filip\Downloads\XAUUSD5.csv --out runs\v2
.venv\Scripts\python.exe xau_pipeline.py signal --csv <świeży eksport> --model runs\v2\final
```
Koszty: `--spread-usd`, `--slippage-usd`, `--commission-usd-per-oz` (wpisz realne wartości swojego brokera).

## Wynik (06.11.2026, spread 0.30 + poślizg 0.05 $/oz)
- Walk-forward 2023–03.2026: żadna konfiguracja nie przeszła kryterium odporności (≥150 transakcji, ≥60% okien na plusie).
- OOS 01.04–31.07.2026: 126 transakcji (tylko long), win rate 34%, −16.3R, PF 0.83 – na poziomie losowych wejść (49. percentyl).
- Wniosek: brak wykazanej przewagi. Nie handlować tym na realnym koncie.

Okres kwiecień–lipiec 2026 został już obejrzany – kolejne zmiany trzeba sprawdzać na NOWYCH danych (sierpień–listopad 2026, brak w obecnym pliku).

## Świeży test: 03.08–30.10.2026 (dane, których nikt wcześniej nie widział; modele zamrożone)
`xau_pipeline.py evaluate --csv "XAUUSD5 (1).csv" --model runs/<m>/final --start 2026-08-01 --out runs/fresh_augoct_<m>`

| model | jak wybrany | transakcje | win rate | wynik | PF | vs losowe wejścia |
|---|---|---|---|---|---|---|
| v2 (long, sl1.5/tp3) | z góry, walk-forward | 95 | 27% | −25.1R | 0.66 | 6. percentyl |
| smoke (short, sl1.5/tp1.5, trening od 2023) | po fakcie, na IV–VII | 142 | 54% | +13.3R | 1.21 | 100. percentyl |

Złoto w tym okresie: −$201. Smoke to hipoteza (trenowanie tylko na ostatnich latach, wysoka zmienność), nie dowód:
wybrany po obejrzeniu IV–VII, tylko shorty, sierpień −9.7R, liczba transakcji silnie zależy od założonego spreadu (cecha `cost_atr`).

## Test hipotezy "trenuj tylko na ostatnich 3 latach" (walk-forward 2012H1–2026Q1, 29 okien)
Kryteria zapisane przed testem: `runs/hypothesis_rolling.md`. Pełny wynik: `runs/analysis_rolling.txt`.

- **H1 (reguła smoke: short, sl1.5/tp1.5, próg 0, okno 3 lata): NIEZALICZONA.** 1465 transakcji, −105.6R, SQN −2.8,
  tylko 4 z 19 aktywnych okien na plusie, strata zarówno przy rosnącym (−58.7R), jak i spadającym złocie (−46.8R).
- **H2 (okno kroczące lepsze od rosnącego): NIEZALICZONA.** ROLL3 lepsze tylko w 26.5% kombinacji; w żadnym wariancie
  nie ma ani jednej odpornej konfiguracji.
- Model wybiera transakcje lepsze od losowych (−0.07R vs −0.25R średnio), ale przewaga jest mniejsza niż koszty.
- Wniosek: zysk smoke w IV–X 2026 to najpewniej trafienie w reżim (spadające złoto + bardzo wysoka zmienność), nie trwała przewaga.

## v3: szerokie stopy i dłuższe pozycje (walk-forward 2012H1–2026Q1, 29 okien, 108 kombinacji) – 14.11.2026
Plan i kryteria zapisane przed testem: `runs/hypothesis_v3_wide.md`. Wynik: `runs/analysis_v3_wide.txt`, `runs/wf_v3_wide/v3_criteria.csv`.
Uruchomienie: `research --barrier-set wide --barrier-atr slow --htf-features --train-subsample 3 --swap-long-pct-year 6 --swap-short-pct-year 1 --wf-only`.

- **Żadna kombinacja nie przeszła wszystkich kryteriów.** Kryterium "≥60% okien na plusie" nie spełniła ani jedna.
- Najlepsza (short, SL 5 / TP 5 × dzienny ATR, próg 0.10): 517 transakcji, +57.8R, SQN 2.63, ale 48 z 57.8R pochodzi
  z 3 okien (2012H1, 2016H2, 2014H1), a od 2019 do 2026Q1 zawarła 35 transakcji z wynikiem ujemnym. Średnio ~1 USD/oz/mies.
- Model nadal wybiera lepiej niż los (100 ze 108 kombinacji ma dodatnią nadwyżkę nad losowymi wejściami), ale nadwyżka
  +0.05–0.15R nie daje stabilnego zysku.
- Cel użytkownika (200 USD/oz/mies.): najlepsze kombinacje dają 1–7 USD/oz/mies. w całej historii i do ~54 USD w 2025–2026Q1.
- Wniosek: trzy niezależne podejścia na samych świecach M5 (wąskie stopy, okno kroczące, szerokie stopy) – brak przewagi
  nadającej się do handlu. Dalsze strojenie na tych samych danych = dopasowywanie do przeszłości.

## v4: czy EURUSD dodaje informację (A/B, walk-forward 2018H1–2026Q1, 17 okien) – 14.11.2026
Plan i kryteria zapisane przed testem: `runs/hypothesis_v4_eurusd.md`. Wyniki: `runs/analysis_v4_wide.txt`, `runs/analysis_v4_narrow.txt`.
Dane EURUSD: `EURUSD5.csv` (ten sam broker), używane od 2015 – wcześniej przesunięcie o 1h względem złota; dziura 05.06–05.11.2026.
Test braku zaglądania w przyszłość dla wszystkich 85 cech: `scripts/causality_check.py` (zaliczony).

| układ | B (z EURUSD) lepsze od A | nadwyżka nad losowymi A → B | kombinacje spełniające kryteria |
|---|---|---|---|
| szerokie stopy | 34% kombinacji | +0.054R → +0.040R | A: 0, B: 0 |
| wąskie stopy | 37% kombinacji | +0.144R → +0.158R | A: 0, B: 0 |

- **Obie hipotezy niezaliczone**: EURUSD nie poprawia wyników, a żadna kombinacja nie nadaje się do handlu.
- Najlepszy wariant (bez EURUSD, same longi, SL 8 / TP 16 × dzienny ATR, do 2 dni): SQN 2.9, ok. 104 USD/oz/mies. w 2025–2026Q1,
  ale tylko 29% okien na plusie i strata, gdy złoto spada – to jazda na trendzie złota, nie przewaga modelu.

## Tryb GPU
`research --model-lib xgb_gpu` liczy modele XGBoostem na karcie (CUDA). Pomiar (`scripts/gpu_bench.py`): 4.1 s zamiast 9.2 s
na jeden trening 400 tys. × 85, ta sama jakość dopasowania. Zainstalowany LightGBM nie ma obsługi GPU.

## v5: sieć neuronowa na GPU (`xau_seqnet.py`, walk-forward 2018H1–2026Q1, 17 okien) – 14.11.2026
Plan i kryteria zapisane przed testem: `runs/hypothesis_v5_seqnet.md`. Wyniki: `runs/analysis_v5_wide.txt`, `runs/analysis_v5_narrow.txt`.
Uruchomienie: `xau_seqnet.py --csv "XAUUSD5 (1).csv" --out runs/v5_seqnet --data-start 2015-01-01 --wf-first-test 2018-01-01` (ok. 25 min na RTX 3090).
Transformer (96 świec × 16 cech + kontekst), 24 cele naraz (long/short × 12 konfiguracji wyjść), średnia z 3 sieci na okno.

- Sieć uczy się czegoś realnego: błąd na danych kontrolnych niższy o 0.6–3.8% niż przy zgadywaniu średniej, w każdym z 17 okien.
- **Żadna kombinacja nie przeszła kryteriów** (wąskie: 0, szerokie: 0). Nadwyżka nad losowymi wejściami: wąskie +0.111R
  (model drzewiasty +0.144R), szerokie +0.042R (drzewiasty +0.054R) – sieć nie jest lepsza od modelu drzewiastego.
- Najbliżej: long, SL 8 / TP 16 × dzienny ATR, próg 0.05 – 506 transakcji, 71% okien na plusie, ok. 117 USD/oz/mies. w 2025–2026Q1,
  ale SQN 2.03 (< 2.5) i −20R w okresach spadku złota. To nadal głównie trend złota.
- Wniosek końcowy po pięciu testach: na danych M5 złota (także z EURUSD) nie ma wykazanej przewagi do handlu.
