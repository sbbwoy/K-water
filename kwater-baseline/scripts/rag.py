"""Deterministic Korean sparse retrieval over active legal records and training cases."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log, sqrt
import re
import unicodedata


_ARTICLE = re.compile(r"(?:제)?0*(\d+)(?:(?:조(?:의|-)?|의|-)(\d+))?(?:조)?")
_UNIT = re.compile(r"(?:제)?0*(\d+)(?:항|호)?")
_WORD = re.compile(r"[가-힣]{2,}|[a-z0-9]{2,}")
_AMENDMENT = re.compile(r"<[^>]*>|\[(?:본조|전문|제목)[^\]]*\]")
_STOP = frozenset(
    "사업주는 사업주 근로자가 근로자 해당 경우 위험 작업에는 작업을 작업하는 "
    "하여야 한다 있다 없도록 경우에는 아니하다 등에 위한 의하여 따라 다음 "
    "위하여 준수하여야 조치를 조치하도록 안전하게 작업자가 보인다 "
    "확보한다 설치한다 실시한다 방지한다".split()
)
_SCOPE_TYPES = {"article", "paragraph", "item", "subitem"}


def _compact(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or "")))


def _reference_key(ref):
    name = _compact(ref.get("law_name"))
    article = _ARTICLE.fullmatch(_compact(ref.get("article")))
    if not name or article is None:
        return None
    base, branch = article.groups()
    units = []
    for field in ("paragraph", "item"):
        raw = _compact(ref.get(field))
        unit = _UNIT.fullmatch(raw)
        if raw and (unit is None or int(unit[1]) <= 0):
            return None
        units.append(int(unit[1]) if unit else None)
    subitem = _compact(ref.get("subitem")).removesuffix("목") or None
    return name, int(base), int(branch) if branch else None, *units, subitem


def _reference(record, key):
    _, article, branch, paragraph, item, subitem = key
    result = {
        "law_name": record["law_name"],
        "article": f"{article}-{branch}" if branch is not None else article,
    }
    for name, value in (("paragraph", paragraph), ("item", item), ("subitem", subitem)):
        if value is not None:
            result[name] = value
    return result


@lru_cache(maxsize=8192)
def _features(value):
    value = unicodedata.normalize("NFKC", value).lower()
    value = _AMENDMENT.sub(" ", value)
    features = Counter()
    for word in _WORD.findall(value):
        if word in _STOP or word.isdigit():
            continue
        features["w:" + word] += 1.5
        if "가" <= word[0] <= "힣":
            for size in (2, 3):
                for i in range(len(word) - size + 1):
                    features[word[i:i + size]] += 1.0
    return features


def _query_features(hazard, scene_note):
    features = Counter()
    for value, weight in (
        (hazard.get("evidence"), 1.0),
        (hazard.get("prevention"), 1.0),
        (scene_note, 0.42),
    ):
        for term, count in _features(str(value or "")).items():
            features[term] += weight * count
    return features


class _SparseIndex:
    def __init__(self, documents):
        self.postings = defaultdict(list)
        frequencies = Counter(term for document in documents for term in document)
        self.idf = {
            term: min(5.0, log((len(documents) + 1) / (frequency + 1)) + 1.0)
            for term, frequency in frequencies.items()
        }
        for index, document in enumerate(documents):
            for term, weight in self._vector(document).items():
                self.postings[term].append((index, weight))

    def _vector(self, features):
        weights = {
            term: log(1 + count) * self.idf[term]
            for term, count in features.items()
            if term in self.idf
        }
        norm = sqrt(sum(weight * weight for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()} if norm else {}

    def scores(self, features):
        scores = defaultdict(float)
        for term, query_weight in self._vector(features).items():
            for index, document_weight in self.postings[term]:
                scores[index] += query_weight * document_weight
        return scores


class LawRetriever:
    """Rank canonical references and expose the exact records used as sources."""

    def __init__(self, laws, train=None):
        self._records = {}
        for law in laws:
            if law.get("record_type") not in _SCOPE_TYPES or law.get("status") != "active":
                continue
            key = _reference_key(law)
            if key is None or not law.get("text"):
                continue
            current = self._records.get(key)
            if current is None or str(law.get("effective_date") or "") > str(current.get("effective_date") or ""):
                self._records[key] = law

        self._keys = list(self._records)
        law_ids = {key: index for index, key in enumerate(self._keys)}
        records_by_id = {law.get("id"): law for law in self._records.values() if law.get("id")}
        law_documents = [
            self._law_features(law, records_by_id.get(law.get("parent_id")))
            for law in self._records.values()
        ]
        self._law_index = _SparseIndex(law_documents)

        self._case_index = {}
        self._case_refs = defaultdict(list)
        self._priors = defaultdict(Counter)
        case_documents = defaultdict(list)
        for row in train or ():
            target = row.get("target", row)
            for hazard in target.get("hazards", ()):
                code = str(hazard.get("code") or "").strip().lower()
                refs = tuple(dict.fromkeys(
                    law_ids[key]
                    for ref in hazard.get("related_laws", ())
                    if (key := _reference_key(ref)) in law_ids
                ))
                features = _query_features(hazard, target.get("scene_note"))
                if code and refs and features:
                    self._case_refs[code].append(refs)
                    case_documents[code].append(features)
                    self._priors[code].update(refs)

        for code, documents in case_documents.items():
            self._case_index[code] = _SparseIndex(documents)

    @staticmethod
    def _law_features(law, parent):
        body = str(law["text"])
        title = str(law.get("title") or "")
        parts = ((body, 1.0), (title, 1.9))
        if parent:
            lead = str(parent.get("heading_text") or parent["text"]).splitlines()[0]
            parts += ((lead[:250], 0.20),)
        result = Counter()
        for value, weight in parts:
            for term, count in _features(value).items():
                result[term] += weight * count
        return result

    def source(self, reference):
        """Return the active corpus row, including its exact text and source URL."""
        row = self._records.get(_reference_key(reference))
        return dict(row) if row is not None else None

    def select(self, hazard, scene_note=""):
        """Return up to five canonical references in descending relevance order."""
        features = _query_features(hazard, scene_note)
        if not features:
            return []
        code = str(hazard.get("code") or "").strip().lower()
        scores = {
            index: 0.67 * score
            for index, score in self._law_index.scores(features).items()
            if score >= 0.055
        }
        case_index = self._case_index.get(code)
        if case_index:
            self._score_cases(code, case_index.scores(features), scores)
        ranked = sorted(scores, key=lambda index: (-scores[index], index))
        return [
            _reference(self._records[self._keys[index]], self._keys[index])
            for index in ranked[:5]
        ]

    def _score_cases(self, code, similarities, scores):
        neighbors = sorted(
            (i for i, score in similarities.items() if score >= 0.065),
            key=lambda i: (-similarities[i], i),
        )[:25]
        if not neighbors:
            return
        support = defaultdict(list)
        for i in neighbors:
            for position, law_index in enumerate(self._case_refs[code][i]):
                support[law_index].append(similarities[i] * (1.0 if position == 0 else 0.92))
        count = len(self._case_refs[code])
        for law_index, matches in support.items():
            matches.sort(reverse=True)
            strongest = matches[0]
            repeated = sum(matches[1:5]) / 4
            prior = sqrt(self._priors[code][law_index] / count)
            scores[law_index] = (
                scores.get(law_index, 0.0)
                + 0.97 * strongest
                + 0.35 * repeated
                + 0.13 * prior
            )
