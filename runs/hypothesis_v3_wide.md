# Plan v3 zapisany PRZED testem (14.11.2026)

## Dlaczego ten kierunek
Dotychczasowe wyniki: model wybiera transakcje lepsze od losowych (−0.07R vs −0.25R), ale koszt transakcji
(spread 0.30 + 2×poślizg 0.05 = 0.40 $/oz) to 15–50% ryzyka przy stopach 1–2 ATR(M5). Jedyna dźwignia, która
nie wymaga zgadywania, to zmniejszenie udziału kosztów: szersze stopy i dłuższe trzymanie pozycji
(odpowiednik handlu sygnałami H1/H4, ale z wejściem na M5).

## Zmiany (ustalone z góry)
1. Bariery w jednostkach WOLNEGO ATR (średni True Range z ostatnich 288 barów M5 = 1 dzień):
   sl3_tp3_h72, sl3_tp6_h144, sl5_tp5_h144, sl5_tp10_h288, sl8_tp8_h288, sl8_tp16_h576.
2. Swap za każdą noc trzymania pozycji: long 6%/rok ceny, short 1%/rok ceny (obie strony płacą – ostrożnie).
3. Dodatkowe cechy z wyższych interwałów (zwroty 2–20 dni, EMA ~10 dni, pozycja w kanale 5/20 dni, zmienność 5/20 dni).
4. Trening na co 3. barze (etykiety przy długich horyzontach mocno się pokrywają), okno rosnące od 2009.
5. Progi oczekiwanego R: 0.0, 0.02, 0.05, 0.10, 0.15, 0.20; tryby: both / long / short.
   Razem 6 × 6 × 3 = 108 kombinacji.
6. Koszty bez zmian: spread 0.30, poślizg 0.05 na wejściu i na wyjściach rynkowych.

## Test
Walk-forward, 29 półrocznych okien 2012H1 … 2026Q1.

## Kryteria (wszystkie naraz)
- ≥ 300 transakcji łącznie,
- średnie R > 0 i SQN ≥ 2.5 (SQN ≥ 3.0 = mocny wynik; 2.5–3.0 = kandydat tylko na konto demo),
- ≥ 60% z 29 okien na plusie,
- średnie R wyższe niż średnie R losowych wejść w tę samą stronę (żeby nie był to sam dryf złota),
- suma R dodatnia osobno w oknach, gdy złoto rosło, i osobno, gdy spadało.

Jeśli żadna kombinacja nie przejdzie: wynik = brak przewagi, bez dalszego dłubania w tych samych danych.
Jeśli przejdzie: model końcowy na 2019–03.2026 i JEDNO sprawdzenie na IV–X 2026. Ten okres był już oglądany
przy innych modelach, więc traktuję go tylko jako potwierdzenie (wynik > 0 i powyżej mediany losowych wejść),
nie jako dowód.

## Czego NIE robię
Nie zmieniam progów, barier ani cech po zobaczeniu wyniku. Nie wybieram konfiguracji na podstawie 2026.
