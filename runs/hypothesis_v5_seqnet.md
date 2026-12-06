# Plan v5 zapisany PRZED testem (14.11.2026): sieć neuronowa ucząca się z sekwencji świec, na GPU

## Po co
Ostatni nietestowany typ modelu. Dotychczas (v2–v4) modele drzewiaste na ręcznie zbudowanych cechach dawały
nadwyżkę nad losowymi wejściami +0.05–0.15R, za małą na stabilny zysk. Pytanie: czy sieć widząca surowy przebieg
ostatnich świec znajdzie więcej.

## Model (ustalony z góry) – `xau_seqnet.py`
- Wejście 1: sekwencja ostatnich 96 świec M5 (8h), 16 cech bez skali na świecę (zwrot, zakres, korpus, knoty,
  wolumen względny, pora dnia, przerwa czasowa, RSI, pozycja w kanale itd.).
- Wejście 2: kontekst z ostatniej świecy – wszystkie cechy z `xau_pipeline.py` łącznie z dziennymi (bez EURUSD).
- Transformer 3 warstwy, d=128, 4 głowy + MLP kontekstu; jedna sieć przewiduje oczekiwany wynik netto w R dla
  24 celów naraz: long i short × 12 konfiguracji wyjść (6 wąskich jak v2, 6 szerokich jak v3).
- Etykiety = wynik tej samej symulacji transakcji co w backteście (koszty: spread 0.30 + poślizg 0.05; swap 6%/1% w szerokich).
- Trening: co 2. bar, AdamW, maks. 12 epok, wczesne zatrzymanie na ostatnich 10% okresu treningowego,
  średnia z 3 sieci (różne ziarna losowe). Standaryzacja cech tylko na danych treningowych danego okna.

## Test
Walk-forward jak w v4: dane od 2015, okno rosnące, 17 okien testowych 2018H1 … 2026Q1.
Progi i tryby jak w v4 (wąskie: 0/0.05/0.10/0.15/0.20/0.30/0.40; szerokie: 0/0.02/0.05/0.10/0.15/0.20; both/long/short).

## Kryteria (te same co v4, wszystkie naraz, osobno dla wąskich i szerokich)
- ≥ 200 transakcji, średnie R > 0, SQN ≥ 2.5,
- ≥ 60% z 17 okien na plusie,
- średnie R > losowe wejścia w tę samą stronę,
- suma R dodatnia osobno przy rosnącym i przy spadającym złocie.
Pomocniczo: porównanie z modelem drzewiastym z v4 (te same okna): odsetek kombinacji z wyższym łącznym R
i nadwyżka nad losowymi wejściami. Raportuję też USD/oz/mies. (cel: 200), bez używania go do wyboru.

Jeśli nic nie przejdzie: brak przewagi także dla sieci; koniec szukania na tych danych.
Jeśli przejdzie: model końcowy na 2019–03.2026 i jedno potwierdzenie na IV–X 2026.
Nie zmieniam architektury, progów ani cech po zobaczeniu wyniku.
