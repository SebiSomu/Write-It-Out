import math, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from collections import Counter
from app.vocabulary import entropy_bits, by_month, summarize
assert entropy_bits(Counter({'a': 1})) == 0
assert entropy_bits(Counter({'a': 2, 'b': 2})) == 1.0
assert math.isclose(entropy_bits(Counter('abcd')), 2.0)
assert summarize(['a', 'b'])['entropy_bits'] is None            # under 5 labels
assert summarize(list('aabbc'))['entropy_bits'] == round(entropy_bits(Counter('aabbc')), 3)
labels = [('calm', '2026-11-30T22:30:00+00:00'),   # 00:30 on 1 Dec in Bucharest
          ('calm', '2026-11-10T10:00:00+00:00'), ('tired', '2026-11-12T10:00:00+00:00'),
          ('tired', '2026-12-02T10:00:00+00:00'), ('wistful', '2026-12-02T11:00:00+00:00')]
utc = by_month(labels, 0); buc = by_month(labels, 120)
assert [m['month'] for m in utc['months']] == ['2026-12', '2026-11']
assert utc['months'][1]['labels'] == 3 and buc['months'][1]['labels'] == 2   # timezone moves one label
dec = buc['months'][0]
assert dec['labels'] == 3 and dec['distinct'] == 3 and dec['new_words'] == ['wistful']   # calm, tired seen in Nov
assert dec['words'][0] == {'word': 'calm', 'count': 1}
assert buc['total'] == {'labels': 5, 'distinct': 3, 'entropy_bits': round(entropy_bits(Counter({'calm':2,'tired':2,'wistful':1})), 3)}
assert by_month([])['months'] == [] and by_month([])['total']['labels'] == 0
print('vocabulary unit OK')
