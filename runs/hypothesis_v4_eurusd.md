# Plan v4 zapisany PRZED testem (14.11.2026): czy EURUSD dodaje informację

## Dane
- EURUSD M5 z tego samego brokera (`EURUSD5.csv`). DXY niedostępny w MT4 użytkownika.
- Kontrola jakości przed testem: w latach 2011–2014 EURUSD jest przesunięty o ~1h względem złota, od 12.2014 czas
  zgadza się co do świecy (`scripts/aux_month_shift.py`). Dlatego używam danych tylko od 2015-01-01.
- W pliku EURUSD jest dziura 05.06–05.11.2026; nie wpływa na walk-forward (kończy się 31.03.2026).

## Test (A/B, wszystko poza cechami EURUSD identyczne)
Walk-forward, okno rosnące od 2015, 17 okien testowych 2018H1 … 2026Q1, dwa układy:
- WĄSKI: bariery domyślne (1–2 × ATR(14), do 6h), progi 0/0.05/0.10/0.15/0.20/0.30/0.40, bez swapu (jak v2),
- SZEROKI: jak v3 (3–8 × dzienny ATR, do 2 dni, swap 6%/1%, cechy dzienne, co 3. bar, progi 0/0.02/0.05/0.10/0.15/0.20).
Każdy układ w wersji A (bez EURUSD) i B (z cechami EURUSD). Koszty: spread 0.30 + poślizg 0.05.

## Cechy EURUSD (ustalone z góry, wszystkie z barów ≤ t)
zwroty EUR 1/3/6/12/48/288 barów w jednostkach ATR EUR; zmienność krótka/długa; odległość od EMA 50/200; pozycja
w kanale 288; RSI; korelacja i beta złoto–EUR (288 i 1440 barów); "reszta" złota względem EUR
(zwrot złota − beta × zwrot EUR) dla 3/12/48 barów.

## Kryteria
H_A/B (EURUSD pomaga): w danym układzie wersja B ma wyższy łączny R niż A w > 60% kombinacji, w których
przynajmniej jedna wersja handluje, ORAZ średnia nadwyżka nad losowymi wejściami (excess_R, ważona transakcjami) jest w B wyższa niż w A.

H_handel (jest co uruchamiać): co najmniej jedna kombinacja B spełnia wszystkie naraz:
- ≥ 200 transakcji, średnie R > 0, SQN ≥ 2.5,
- ≥ 60% z 17 okien na plusie,
- średnie R > losowe wejścia w tę samą stronę,
- suma R dodatnia osobno w oknach rosnącego i spadającego złota.

Raportuję też USD/oz/mies. (cel użytkownika: 200), ale nie używam go do wyboru.
Jeśli H_handel nie przejdzie: brak przewagi także z EURUSD; nie stroję dalej na tych danych.
Jeśli przejdzie: potrzebny ponowny eksport EURUSD (dziura VI–XI 2026) do jednorazowego potwierdzenia na IV–X 2026.
