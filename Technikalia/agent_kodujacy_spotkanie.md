# Agent do kodowania: założenia i pytania

Planujemy agenta, który sam zmienia kod, uruchamia testy i otwiera PR-y. Ma działać na modelu Qwen3.6-35B uruchomionym u nas.

## Ograniczenia sprzętowe

- Mamy dwie karty RTX 5090 po 32 GB i na razie nie dostaniemy więcej.
- Jedną trzeba w całości przeznaczyć na model agenta, a druga zostaje na pozostałe usługi.
- Model będzie skompresowany, więc jego jakość musimy zmierzyć na naszych zadaniach.
- Kontekst to ok. 64k, mniej niż 128k zalecane przez twórców. Duże zadania trzeba dzielić na mniejsze.
- Równolegle będzie działać ograniczona liczba zadań. Dokładną liczbę pokaże test.
- Nie ma zapasu sprzętu: awaria karty z modelem zatrzymuje agenta i wszystkie aplikacje, które z niego korzystają.

## Czego na pewno NIE należy oczekiwać

- **Bezbłędności.** Każdy PR przegląda i merguje człowiek.
- **Znajomości całego kodu na pamięć.** Agent widzi to, co wyszuka i przeczyta, więc może coś przeoczyć.
- **Domyślania się wymagań**, których nikt nie zapisał.
- **Gwarancji, że zmiana działa.** Przejście testów potwierdza tylko to, co testy sprawdzają.
- **Samodzielnego projektowania architektury** i dużych refaktorów przez wiele modułów.
- **Poziomu najlepszych komercyjnych modeli z chmury.**

## Pytania do ustalenia

### Cel

1. Jakie zadania na początek: błędy, testy, aktualizacje zależności, nowe funkcje?
2. Po czym uznamy pilotaż za udany?

### Interakcja i sposób pracy

3. Gdzie z nim rozmawiamy: w Jirze, w osobnym czacie, w IDE czy w komentarzach do PR? Od czego zaczynamy?
4. Czy bierze każde zadanie z Jiry, czy tylko oznaczone lub przypisane do niego?
5. Co z zadania do niego trafia: opis, komentarze, załączniki, zadania powiązane? Czy potrzebny jest szablon opisu?
6. Czy najpierw pokazuje plan do akceptacji, czy od razu otwiera PR?
7. Co robi przy niejasnym zadaniu: dopytuje (gdzie i jak długo czeka) czy przyjmuje założenia i opisuje je w PR?
8. Jak zgłaszamy poprawki: komentarzem w PR, po którym agent sam je nanosi, czy człowiek przejmuje gałąź? Ile takich rund?
9. Czy potrzebny jest też czat do samych pytań o kod, bez wprowadzania zmian?
10. Jak widać, co agent właśnie robi, i czy można go przerwać?
11. Czy ma pamiętać uwagi z przeglądów i zasady zespołu? Gdzie je zapisujemy i kto je aktualizuje?
12. W jakim języku pisze komentarze, commity i opisy PR?

### Sprzęt i model

13. Czy możemy wyłączyć obecny model i przenieść jego aplikacje na nowy?
14. Kto jeszcze korzysta z tych kart i kto decyduje o ich podziale?
15. Czy możemy zaktualizować vLLM (serwer modeli) na klastrze?
16. Czy wystarczy, że zadania wykonują się po kolei? (nie ma ich dużo)
17. Kto utrzymuje modele i reaguje, gdy coś padnie?

### Kod i środowisko

18. Które repozytoria i języki? Które repozytorium na pilotaż? Skąd agent wie, którego dotyczy zadanie?
19. Czy projekt i testy da się uruchomić w czystym kontenerze? Czy testy są stabilne?
20. Gdzie jest dokumentacja i czy jest aktualna?

### Bezpieczeństwo

21. Do czego agent ma dostęp: sieć, sekrety, bazy, środowiska?
22. Które repozytoria może czytać i kto może mu zlecać zadania?

### Organizacja

23. Kto przegląda jego PR-y i ma na to czas?
24. Czy dostaniemy historię Jiry i powiązane repozytoria? Ile jest zamkniętych zadań z PR-em?

## Czego potrzebujemy, żeby sprawdzić, czy agent sobie radzi

- Zamknięte zadania z Jiry: opis, komentarze, typ i załączniki.
- Repozytoria z pełną historią gita.
- Powiązanie zadania ze zmianą, np. klucz Jiry w commicie lub PR.
- Sposób na uruchomienie projektu i testów w stanie sprzed zmiany.
- Osobę z zespołu, która oceni wyniki tam, gdzie testy nie wystarczą.

Test: cofamy repozytorium do stanu sprzed zadania, dajemy agentowi opis i porównujemy wynik z tym, co zrobił człowiek. Agent nie może widzieć rozwiązania (późniejszej historii ani komentarzy, które je zdradzają).

## Propozycja

Pilotaż na jednym repozytorium z dobrymi testami, z wąskim typem zadań, przez 4–6 tygodni i z progiem sukcesu ustalonym przed startem.

Sposób pracy na start:

1. Ktoś oznacza zadanie w Jirze etykietą dla agenta.
2. Agent pisze w komentarzu plan albo pytania.
3. Po akceptacji planu otwiera PR.
4. Poprawki zgłaszamy komentarzami w PR, a merguje człowiek.

Osobny czat do pytań o kod można dodać w drugim etapie.

## Pomoc w testach (proponowana na pierwszy etap)

Dlaczego od testów: nie zmienia kodu produkcyjnego, wynik łatwo sprawdzić, a lepsze testy pomagają agentowi w późniejszych zadaniach.

- Pisze testy jednostkowe dla wskazanej funkcji lub modułu.
- W PR dopisuje brakujące testy i wskazuje nieobsłużone przypadki brzegowe.
- Dla błędu z Jiry najpierw pisze test, który go odtwarza, a potem proponuje poprawkę.
- Wyjaśnia, dlaczego test padł: błąd w kodzie, w teście czy test niestabilny.
- Pokazuje ważne fragmenty kodu bez testów.
- Z opisu zadania układa scenariusze do testów ręcznych.

Uwaga: agent może napisać test, który przechodzi, a niczego nie sprawdza, albo utrwala istniejący błąd. Test przegląda człowiek i warto sprawdzić, czy pada po celowym zepsuciu kodu.

Pytania:

- Kto dziś pisze testy i czy są testerzy?
- Jakie jest pokrycie testami i jakich narzędzi używacie?
- Chodzi o testy jednostkowe czy też integracyjne i E2E?

## Jeśli ma być osobny czat

Każdy użytkownik ma własne konto, najlepiej z logowaniem firmowym (SSO lub AD).

- Na start: pytania o kod z wskazaniem plików i linii, wybór repozytorium i gałęzi, zlecanie zadań, podgląd pracy agenta z przyciskiem „stop”, historia rozmów, ocena odpowiedzi.
- Później: analiza wklejonych logów, udostępnianie rozmów, powiadomienia, statystyki.
- W profilu: historia, zlecone zadania, ustawienia i uprawnienia pobrane z Gita i Jiry. Agent nie może pokazać komuś kodu, do którego ta osoba nie ma dostępu.
- Do ustalenia: czy rozmowy są prywatne, kto widzi logi i kto może zlecać zmiany w kodzie.
