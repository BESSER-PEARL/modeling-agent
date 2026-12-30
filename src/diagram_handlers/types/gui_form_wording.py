"""What the words on a form say it does: does its button look something up, or keep what people enter?

A label is read by its verb, which stands first ("Find a book", "Rechercher un livre") or, in German,
Luxembourgish, Dutch and others, last ("Buch suchen"). A noun for a search counts only when the rest of the
label merely runs it ("Quick search", "Lancer la recherche"). A verb that keeps or sends something wins over
all of these ("Filter hinzufügen", "Search and save"). What a label looks for is handed back, so that the
caller can compare it with the class of the form: "Find a tutor" on a tutor request is no search of requests.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, List, NamedTuple, Optional


def _set(words: str) -> frozenset:
    return frozenset(words.split())


# Verbs of looking something up in what is there. Some are also the noun for it in their language.
_SEARCH = _set(
    "search filter lookup browse suchen filtern sichen zoek zoeken filteren buscar busca busque cercar cercare cerca "
    "rechercher recherchez recherche chercher cherchez filtrer filtrez filtrar filtra filtrare pesquisar pesquise pesquisa "
    "procurar szukaj wyszukaj hledat hledej vyhledat sök søk søg søge søke hae etsi keres keresés caută căuta cauta ara cari tìm "
    "поиск искать пошук шукати αναζήτηση بحث ابحث חיפוש חפש खोज खोजें 검색")
# Verbs that also ask somebody to find something for the visitor
_FIND = _set("find finden fannen vind vinden trouver trouvez encontrar encuentra encontre trovare trova hitta znajdź najít bul "
             "найти найди знайти 찾기")
_VERBS = _SEARCH | _FIND
# Last in a label, these are its verb; the others are a noun there ("Order filter", "Report a find")
_LAST_VERBS = _set("suchen filtern sichen zoeken filteren finden fannen vinden rechercher chercher filtrer buscar filtrar "
                  "cercare filtrare ara bul खोज खोजें 검색 찾기 keresés")
_NOUNS = _set("search find filter filters lookup suche recherche filtre filtres filtro filtros filtri búsqueda busqueda busca "
              "ricerca pesquisa zoekopdracht")
_RESULTS = _set("results matches hits ergebnisse treffer résultats resultats resultados risultati resultaten resultater")
_SHOW = _set("show see view display anzeigen zeigen zeige afficher voir mostrar ver mostra vedi tonen toon weisen uweisen")

# Verbs that keep or send what people enter, wherever they stand
_SAVING = _set(
    "add create save send submit hinzufügen hinzufuegen speichern sichern anlegen erstellen senden absenden schicken abschicken "
    "einreichen bestellen buchen melden eintragen kaufen ajouter créer creer enregistrer sauvegarder envoyer soumettre commander "
    "réserver reserver añadir anadir agregar crear guardar enviar reservar solicitar aggiungi aggiungere crea creare salva salvare "
    "invia inviare prenota toevoegen opslaan aanmaken verzenden versturen boeken adicionar criar salvar bäisetzen derbäisetzen "
    "späicheren schécken dodaj zapisz wyślij ekle kaydet gönder добавить сохранить отправить додати зберегти надіслати 추가 저장")
# These are verbs only in front or after "and": "Request a search", "Find and book", but "Find a book"
_SAVING_IN_FRONT = _set("book order request report register reserve buy post join publish demander signaler")
_AND = _set("and und et y e en og och")

# Words that only run a search, and words that say nothing by themselves
_RUNNING = _set(
    "quick fast advanced simple apply start run go begin launch click now all reset clear please here do jetzt schnell schnelle "
    "erweiterte einfache starten anwenden zurücksetzen los lancer lancez démarrer appliquer rapide avancée iniciar "
    "aplicar rápida avanzada avvia avviare applica applicare avanzata veloce snelle toepassen uitgebreid "
    "avançada uwenden kiếm")
# "New search" runs one, "New filter" makes one
_NEW = _set("new neue nouvelle nueva nuova nieuwe nova nei")
# "Suche nach Büchern", "Búsqueda de libros"
_OF = _set("nach for de di per por van")
_BY = _set("by with nach mit par por per op")
_SMALL = _BY | _set("a an the to for in of your our ein eine einen der die das den dem un une des de la le les du el los las una "
                    "uno il lo i gli l het een naar em no na um uma no")

_CJK_SEARCH = re.compile("搜索|搜尋|查找|検索|검색|खोज|[🔍🔎]")
_CJK_SAVING = re.compile("追加|保存|登録|送信|添加|提交|新增")
_NEUTRAL = _set("go ok okay submit enter ir los")
# "Büchersuche", but not "Besuche" or "Gesuche"
_SEARCH_COMPOUND = re.compile(r"(?!(?:be|ver|unter|er|ge|auf|heim)suche$)\w+suche")
_SIGN_IN = re.compile(r"(log ?in|sign ?in)\b", re.IGNORECASE)
_SEARCH_NAME = re.compile(
    r"(?:^|[^a-z])(?:search|filter|lookup|query|q)(?:[^a-z]+(?:form|bar|box|panel|field|input|text|term))?$")


class SearchWording(NamedTuple):
    """How a label speaks of a search: ``sure`` when nothing but a search is meant, and what it ``wants`` found."""

    sure: bool
    wants: List[str]
    by: bool  # it says by what ("Search by title")


def label_words(text: Any) -> List[str]:
    """The words of *text* in lowercase, letters of any script."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", unicodedata.normalize("NFC", str(text or "")).replace("&", " and "))
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text.lower().replace("\u0307", ""))
    return re.sub(r"\blook up\b", "lookup", text).split()


def search_wording(label: Any, class_names: List[str]) -> Optional[SearchWording]:
    """What *label* says about looking something up, None when it does not. A class may be called like a
    search ("Search profile"): its name in a label is no verb."""
    words = label_words(label)
    for name in class_names:
        phrase = label_words(name)
        if len(phrase) > 1 and set(phrase) & (_VERBS | _NOUNS):
            at = next((i for i in range(len(words)) if words[i:i + len(phrase)] == phrase), None)
            if at is not None:
                words[at:at + len(phrase)] = []
    if not words:
        return SearchWording(True, [], False) if re.search("[🔍🔎]", str(label or "")) else None
    after_and = {b for a, b in zip(words, words[1:]) if a in _AND}
    # "Order search" searches the orders
    in_front = set() if words[1:] and set(words[1:]) <= _NOUNS and [words[0]] in map(label_words, class_names) else {words[0]}
    if set(words) & _SAVING or (in_front | after_and) & _SAVING_IN_FRONT or _CJK_SAVING.search(str(label)):
        return None
    shows = bool(set(words) & _SHOW and set(words) & _RESULTS)
    said = _VERBS | _NOUNS | (_SHOW | _RESULTS if shows else frozenset())
    runs = _RUNNING if any(w.startswith(("filt", "find")) for w in words) else _RUNNING | _NEW
    wants = [
        w for w in words
        if not (w in said | runs | _SMALL | _AND or w.isdigit() or _SEARCH_COMPOUND.fullmatch(w) or _CJK_SEARCH.search(w))
    ]
    by = bool(set(words) & _BY)
    ends = {words[0]} | ({words[-1]} & _LAST_VERBS)
    names_it = words[0] in _NOUNS and words[1:2] and words[1] in _OF or (
        words[-1] == "search" and not set(words) & {"a", "an", "the", "your", "our"})  # "Library search"
    if ends & _SEARCH or names_it or _CJK_SEARCH.search(str(label)) or any(map(_SEARCH_COMPOUND.fullmatch, words)):
        return SearchWording(True, wants, by)
    if ends & _FIND or shows or set(words) & _NOUNS:
        return SearchWording(not wants, wants, by)
    return None


def says_nothing(label: Any) -> bool:
    """Whether a button has no word for what it does ("Go", an arrow)."""
    return set(label_words(label)) <= _NEUTRAL


def signs_in(label: Any) -> bool:
    return bool(_SIGN_IN.match(str(label or "").strip()))


def is_search_name(name: Any) -> bool:
    """Whether a class, id or name in the markup is the one of a search box ("app-search", "q")."""
    return bool(_SEARCH_NAME.search(str(name or "").lower()))
