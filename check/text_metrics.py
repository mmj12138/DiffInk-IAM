"""Shared strict and normalized text metrics; no model/runtime dependencies."""
import unicodedata


TEXT_PROTOCOL = {
    'primary_metric': 'normalized_cer',
    'normalization': 'Unicode casefold; remove Unicode punctuation (category P); collapse whitespace and strip edges; retain word boundaries and non-punctuation symbols',
    'punctuation_policy': 'Delete punctuation without inventing a space: cat-yellow -> catyellow, not cat yellow',
    'aggregation': 'Sum edit errors / sum reference characters across all samples; spaces count. WER uses whitespace tokens. No sample exclusions.',
    'strict_metrics': 'Original cer/wer/count fields retain case, punctuation and spaces. Exact-line accuracy is auxiliary only.',
}


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def normalize_text(text):
    return ' '.join(''.join(c for c in text.casefold()
                           if not unicodedata.category(c).startswith('P')).split())


def counts(reference, prediction):
    return {'reference': reference, 'prediction': prediction,
            'character_errors': distance(reference, prediction), 'reference_characters': len(reference),
            'word_errors': distance(reference.split(), prediction.split()),
            'reference_words': len(reference.split())}


def text_score(reference, prediction):
    return {**counts(reference, prediction),
            'normalized': counts(normalize_text(reference), normalize_text(prediction))}


def _aggregate(values):
    summed = {key: sum(v[key] for v in values) for key in
              ('character_errors', 'reference_characters', 'word_errors', 'reference_words')}
    return {'samples': len(values), **summed,
            'exact_line_accuracy': sum(v['reference']==v['prediction'] for v in values)/len(values) if values else None,
            'cer': summed['character_errors']/summed['reference_characters'] if summed['reference_characters'] else None,
            'wer': summed['word_errors']/summed['reference_words'] if summed['reference_words'] else None}


def aggregate_text(values):
    strict = _aggregate(values)
    # Recompute from raw strings so this also supports existing reports and
    # cannot accidentally reuse a cached result from another normalization.
    normalized = _aggregate([counts(normalize_text(v['reference']), normalize_text(v['prediction']))
                             for v in values])
    return {**strict, 'normalized_cer': normalized['cer'], 'normalized_wer': normalized['wer'],
            'normalized_counts': {k:v for k,v in normalized.items()
                                  if k in ('character_errors','reference_characters','word_errors','reference_words')}}
