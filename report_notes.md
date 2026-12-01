# Materiał do raportu: przygotowanie danych i bazy wiedzy RAG

## 1. Reprezentacja rekordów do RAG
Zbiór wejściowy `data/Fuel_Consumption_2000-2022_cleaned.csv` został wczytany z wykorzystaniem biblioteki pandas. Każdy wiersz opisujący konfigurację pojazdu przekształcono w samodzielny, czytelny dokument tekstowy. Dokument zawiera rok, markę, model, klasę pojazdu, pojemność silnika, liczbę cylindrów, kod skrzyni biegów i paliwa oraz wartości zużycia paliwa i emisji CO₂. Jawne nazwy parametrów i jednostki (L, L/100 km, mpg, g/km) ułatwiają modelowi embeddingowemu powiązanie pytania z właściwą informacją.

Jeden wiersz źródłowy jest traktowany jako jeden dokument. Nie łączono różnych konfiguracji tego samego modelu, ponieważ rekordy mogą różnić się m.in. skrzynią biegów, kodem paliwa lub wartościami zużycia paliwa. Każdy dokument otrzymał stabilny identyfikator techniczny `vehicle_00000`, `vehicle_00001` itd. Wygenerowana reprezentacja jest zapisywana w pliku JSONL `artifacts/vehicle_records.jsonl`.

Przykładowa reprezentacja tekstowa:
> Vehicle model: 2000 ACURA 1.6EL. Vehicle class: COMPACT. Engine size: 1.6 L; cylinders: 4; transmission code: A4; fuel code: X. Fuel consumption: 9.2 L/100 km. Highway consumption: 6.7 L/100 km. Combined consumption: 8.1 L/100 km (35 mpg). CO2 emissions: 186 g/km.

## 2. Metadane
Do każdego dokumentu przypisano metadane odpowiadające polom źródłowym: `year`, `make`, `model`, `vehicle_class`, `engine_size_l`, `cylinders`, `transmission`, `fuel_code`, `fuel_consumption_l_100km`, `highway_l_100km`, `combined_l_100km`, `combined_mpg`, `emissions_g_km` oraz `record_id`. Wartości liczbowe zapisano jako typy liczbowe, a kategorie jako tekst. Dzięki temu można łączyć wyszukiwanie semantyczne z filtrowaniem strukturalnym, np. ograniczyć wyszukiwanie do konkretnego roku lub klasy pojazdu.

Nazwy i kody kategorii zachowano zgodnie ze źródłem. W szczególności kodów paliwa nie rozwijano do nazw paliw, ponieważ bez dodatkowej, zweryfikowanej dokumentacji mogłoby to wprowadzić nieuzasadnione założenia. W zbiorze występują różne zapisy klas (np. wielkość liter i warianty etykiet); skrypt zachowuje oryginalne etykiety, a filtr dokładny dopasowuje dokładną wartość. Normalizację kategorii można dodać jako osobny, jawnie opisany etap, jeżeli jest potrzebna.

## 3. Embeddingi i baza wektorowa
Dokumenty są kodowane modelem `sentence-transformers/all-MiniLM-L6-v2` z biblioteki Sentence Transformers. Model zamienia każdy tekst na wektor liczbowy, który reprezentuje semantyczne cechy opisu. Wyszukiwanie porównuje wektor pytania z wektorami dokumentów. W kodzie włączono normalizację embeddingów, a kolekcję ChromaDB skonfigurowano z metryką odległości cosinusowej.

Embeddingi, dokumenty i metadane są zapisywane w trwałej lokalnej bazie ChromaDB w `artifacts/chroma_db`. Zaletą takiego rozwiązania jest możliwość ponownego uruchomienia wyszukiwania bez przeliczania wszystkich dokumentów za każdym razem. Pierwsze uruchomienie pobiera model embeddingowy i wymaga dostępu do internetu; samo późniejsze wyszukiwanie może działać lokalnie, o ile model znajduje się w cache.

## 4. Weryfikacja wyszukiwania
Skrypt `src/verifySearch.py` uruchamia dwa przykładowe zapytania. Pierwsze sprawdza wyszukiwanie semantyczne dla opisu łączącego niskie zużycie paliwa i niską emisję CO₂. Drugie pokazuje wyszukiwanie z filtrami metadanych: rok 2018, klasa `COMPACT` oraz pojemność silnika od 1,8 do 2,2 l. Dla każdego wyniku wypisywany jest dokument, metadane i odległość zwrócona przez ChromaDB.

Weryfikacja powinna sprawdzać nie tylko to, czy baza zwróciła wyniki, lecz również czy ich pola odpowiadają kryteriom pytania. Mniejsza odległość cosinusowa oznacza większe podobieństwo w przyjętej przestrzeni embeddingów; nie jest jednak bezpośrednią miarą poprawności odpowiedzi. W przypadku pytań o dokładne wartości, rankingi, średnie lub liczebności należy porównać wynik z CSV i wykonać obliczenie strukturalne. Wyszukiwanie wektorowe jest przede wszystkim mechanizmem odnajdywania kontekstu, a nie narzędziem gwarantującym poprawne agregacje numeryczne.

## 5. Zestaw 50 pytań testowych i odpowiedzi referencyjnych
Plik `data/50_test_questions_reference_answers.csv` zawiera 50 pytań, odpowiedzi referencyjne oraz kategorię i notatkę opisującą filtr źródłowy. Zestaw obejmuje:
- pytania o specyfikację konkretnej konfiguracji pojazdu;
- pytania agregujące rekordy dla danego roku;
- pytania agregujące rekordy po dokładnej klasie pojazdu;
- porównania emisji i zużycia paliwa dwóch konfiguracji;
- pytania o minimum zużycia paliwa w danym roku.

Odpowiedzi referencyjne obliczono bezpośrednio na podstawie dostarczonego pliku CSV. Pozwala to oceniać odpowiedzi systemu na podstawie danych, a nie wiedzy ogólnej modelu. W pytaniach o pojedynczy pojazd uwzględniono dodatkowe identyfikatory konfiguracji (np. skrzynię biegów i kod paliwa), ponieważ sama marka i model mogą wskazywać wiele wierszy. W pytaniach agregujących podano liczebność i średnie policzone dla wskazanego podzbioru.

## 6. Fragment kodu reprezentujący rekord
```python
doc = (
    f"Vehicle model: {year} {make} {model}. "
    f"Vehicle class: {vehicle_class}. "
    f"Engine size: {engine_size} L; cylinders: {cylinders}; "
    f"transmission code: {transmission}; fuel code: {fuel_code}. "
    f"Combined consumption: {combined_l_100km} L/100 km. "
    f"CO2 emissions: {emissions_g_km} g/km."
)
```

## 7. Ograniczenia i decyzje projektowe
1. Jakość wyszukiwania semantycznego zależy od modelu embeddingowego oraz sformułowania zapytania.
2. Wartości liczbowe mogą być słabiej obsługiwane przez podobieństwo semantyczne niż przez filtr lub zapytanie strukturalne.
3. Etykiety klas są zachowywane w oryginalnej postaci; podobne warianty pisowni nie są automatycznie łączone.
4. Dane nie dostarczają kontekstu o rzeczywistych warunkach jazdy ani indywidualnych kosztach eksploatacji — system powinien odpowiadać w granicach pól zbioru.
5. Zestaw pytań należy stosować identycznie dla wariantu baseline, Basic RAG i Advanced RAG, aby porównanie było uczciwe.

## 8. Advanced RAG – filtrowanie metadanych i porównywanie pojazdów
Advanced RAG korzysta z tego samego modelu embeddingowego, bazy i promptu co Basic RAG. Różnica polega na etapie wyszukiwania.

**Rekomendacje.** Z pytania regułami (wyrażenia regularne) wyodrębniane są kryteria: rok, klasa pojazdu, pojemność silnika, liczba cylindrów, rodzaj skrzyni biegów oraz górne limity zużycia paliwa i emisji CO₂. Kryteria są tłumaczone na filtr ChromaDB. Ponieważ w zbiorze ta sama klasa ma różne etykiety zależnie od roku (np. `SUV - SMALL` i `SUV: Small`), każda klasa jest mapowana na wszystkie występujące etykiety. Ogólne określenia (np. „wagon”, „pickup”) obejmują wszystkie rozmiary danej klasy. Słowa „automatic”/„manual” są mapowane na kody skrzyń (`A4`, `AS6`, `M5` …). Wyszukiwanie semantyczne działa dopiero na rekordach spełniających filtr.

**Porównania.** Pytanie uznawane jest za porównanie, jeśli zawiera co najmniej dwa lata modelowe i słowo porównujące (`or`, `vs`, `compare`, `than`). Tekst między kolejnymi latami opisuje jeden pojazd. Dla każdego opisu spośród rekordów danego roku wybierany jest rekord o najwyższej punktacji:
- wymagane jest dopasowanie bazowej nazwy modelu (pierwsze słowo modelu, np. `F150`, `JETTA`),
- punkty za zgodne słowa modelu i markę (marka jest opcjonalna), punkt ujemny za każde niewymienione słowo modelu,
- premia/kara za oznaczenia wersji (`AWD`, `TURBO`, `TDI` …) oraz za zgodność pojemności silnika i skrzyni biegów (także „seven-speed”).

Rozbieżności zapisu nazw obsługują dwie ogólne reguły zamiast aliasów dla konkretnych modeli: sklejanie sąsiednich tokenów (`F-150` → `F150`) oraz dopasowanie skrótów słów (`EXPLORER` ~ `EX`, `CONVERSION` ~ `CONV`). Wartości porównywanych parametrów są pobierane z bazy, a zwycięzca wyznaczany w Pythonie; LLM jedynie formułuje odpowiedź na podstawie podanych wyników.

**Ograniczenia.** Reguły ekstrakcji obsługują typowe sformułowania, ale nie każdą parafrazę. Pojazd musi być poprzedzony rokiem modelowym. Gdy pytanie nie precyzuje konfiguracji (np. brak skrzyni biegów), wybierany jest pierwszy z równorzędnych rekordów. W rekomendacjach z wieloma kandydatami ranking semantyczny nie gwarantuje wyboru pojazdu o najniższym zużyciu.
