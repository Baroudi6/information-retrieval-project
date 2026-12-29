def term_overlap(query, doc):
    query_terms = set(query.lower().split())
    doc_terms = set(doc.lower().split())
    overlap = query_terms.intersection(doc_terms)

    return len(overlap) / len(query_terms) if query_terms else 0


def length_ratio(query, doc):
    query_length = len(query.split())
    doc_length = len(doc.split())

    return query_length / doc_length if doc_length else 0


def term_freq(query, doc):
    query_terms = set(query.lower().split())
    doc_terms = doc.lower().split()
    term_freqs = {}

    for term in query_terms:
        term_freqs[term] = doc_terms.count(term)

    return sum(term_freqs.values()) / len(doc_terms) if doc_terms else 0

