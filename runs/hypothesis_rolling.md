# Hipoteza zapisana PRZED testem (06.11.2026)

Źródło hipotezy: model "smoke" (trening tylko od 2023) zarobił na IV–VII 2026 (+33R) i na VIII–X 2026 (+13.3R),
model trenowany od 2019 przegrał w obu okresach. Wybrany po fakcie, więc wymaga testu na historii.

## Test
Walk-forward, okna testowe półroczne 2012H1 … 2026Q1 (29 okien), dane od 2009, ta sama
logika co `research` (koszty: spread 0.30 + poślizg 0.05 $/oz, te same cechy, symulator, LightGBM).
Dwa warianty treningu, identyczne poza oknem danych:
- **ROLL3**: tylko ostatnie 3 lata przed oknem testowym (kroczące),
- **EXP**: wszystko od 2009 (rosnące).

## H1 (główna) – dokładna reguła smoke pod ROLL3
bariera sl1.5_tp1.5_h24, tylko shorty, próg 0.0. ZALICZONA tylko jeśli wszystkie:
1. łączny wynik > 0 R i SQN ≥ 2.0,
2. ≥ 55% okien z wynikiem > 0 (spośród okien z ≥ 1 transakcją),
3. suma R w oknach, w których złoto ROSŁO, ≥ 0 (czyli nie jest to tylko zakład na spadki złota),
4. średnie R transakcji > średnie R losowego shorta w tych samych oknach.

## H2 (pomocnicza) – czy kroczące 3 lata są lepsze od rosnącego okna
Dla wszystkich 126 kombinacji (6 barier × 7 progów × 3 tryby): odsetek kombinacji, w których ROLL3 ma wyższy
łączny R niż EXP, oraz najlepsza kombinacja wg SQN w każdym wariancie. "Lepsze" = ROLL3 wygrywa w > 60% kombinacji
ORAZ najlepsza kombinacja ROLL3 przechodzi kryteria odporności (≥150 transakcji, ≥60% okien > 0, mean R > 0).

Okresy IV–X 2026 nie biorą udziału w tym teście (już obejrzane).
