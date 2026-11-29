"""Bounded, index-owned cache of exact native FTS5 document frequencies.

Instances belong to a single immutable corpus/index identity. No answer labels,
approximated frequencies or candidate-local statistics are used.
"""
from collections import OrderedDict
from threading import RLock


class VocabularyStatisticsCache:
    def __init__(self, *, source_identity, max_terms=32768):
        if max_terms < 1 or not source_identity:
            raise ValueError('positive cache bound and source identity required')
        self.source_identity = tuple(source_identity)
        self.max_terms = max_terms
        self._values = OrderedDict()
        self._lock = RLock()
        self._hits = self._misses = 0

    def document_frequencies(self, connection, terms):
        terms = tuple(dict.fromkeys(terms))
        if not terms:
            return {}
        with self._lock:
            missing = [term for term in terms if term not in self._values]
            frequencies = {t: self._values[t] for t in terms if t in self._values}
            if missing:
                connection.execute('CREATE VIRTUAL TABLE IF NOT EXISTS temp.ecac_query_vocab USING fts5vocab(main, passages, \'row\')')
                marks = ','.join('?' for _ in missing)
                found = dict(connection.execute(
                    f'SELECT term, doc FROM temp.ecac_query_vocab WHERE term IN ({marks})', missing
                ).fetchall())
                frequencies.update({term: found.get(term) for term in missing})
            self._hits += len(terms) - len(missing)
            self._misses += len(missing)
            for term in terms:
                self._values[term] = frequencies[term]
                self._values.move_to_end(term)
            while len(self._values) > self.max_terms:
                self._values.popitem(last=False)
            return {t: int(frequencies[t]) for t in terms if frequencies[t] is not None}

    def stats(self):
        with self._lock:
            return {'entries': len(self._values), 'hits': self._hits, 'misses': self._misses}


def document_frequencies(connection, terms, statistics=None):
    if statistics is not None:
        return statistics.document_frequencies(connection, terms)
    terms = tuple(dict.fromkeys(terms))
    if not terms:
        return {}
    connection.execute('CREATE VIRTUAL TABLE IF NOT EXISTS temp.ecac_query_vocab USING fts5vocab(main, passages, \'row\')')
    marks = ','.join('?' for _ in terms)
    return dict(connection.execute(
        f'SELECT term, doc FROM temp.ecac_query_vocab WHERE term IN ({marks})', terms
    ).fetchall())
