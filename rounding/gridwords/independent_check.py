"""Independent finite cross-check of integer-grid rounding and a Gray-code identity.

Uses only Python integers. Run with Python 3.9 or higher, without -O.
The universal proof for the classification is in GridWords.lean.
"""
import json

def direct(x, steps):
    for step in steps:
        q, r = divmod(x, step)
        if r * 2 > step or (r * 2 == step and q % 2):
            q += 1
        x = q * step
    return x

def ungray(y):
    x = 0
    while y:
        x ^= y
        y >>= 1
    return x

def trial(b, k):
    power = [b**j for j in range(k + 1)]
    G = power[-1]
    classes, reverse = {}, {}
    table = {}
    brute = (b == 2 and k <= 9) or (b <= 10 and k <= 3)
    for subset in range(1 << (k - 1)):
        mask = (1 << k) | (subset << 1) | 1
        levels = [j for j in range(1, k+1) if (mask >> j) & 1]
        steps = [power[j] for j in levels]
        # Independently locate the end of the zero interval by direct rounding.
        left, right = 0, G
        while right - left > 1:
            mid = (left + right) // 2
            if direct(mid, steps) == 0:
                left = mid
            else:
                right = mid
        r = left
        assert direct(r, steps) == 0 and direct(r+1, steps) == G
        assert direct(-r, steps) == 0 and direct(-r-1, steps) == -G
        if b == 2:
            key = mask | ((mask >> 1) & (mask << 1))
            gray = (mask >> 1) | (mask >> 2)
            assert r ^ (r >> 1) == gray and r == ungray(gray)
            adjacent = 1 | (gray << 1)  # Bit j means mask[j] or mask[j+1].
            restored = (adjacent & (adjacent << 1)) | 1
            assert key == restored
        elif b % 2:
            key = G
            assert r == (G-1)//2
        else:
            key = mask
            # Detect the start of each block in the base-b expansion of r.
            seen = [j for j in range(1,k+1) if (r//power[j-1])%b in (b//2-1,b//2)]
            assert levels == seen
        assert classes.setdefault(key,r) == r
        assert reverse.setdefault(r,key) == key
        if brute:
            # Independent truth table on one full period for every chain.
            vals = tuple(direct(x, steps) for x in range(-G, G))
            assert table.setdefault(key,vals) == vals
    pairs = 0
    if brute:
        for i, (ka, va) in enumerate(table.items()):
            for kb, vb in list(table.items())[:i]:
                first = next(x for x in range(G) if va[x+G] != vb[x+G])
                assert first == min(classes[ka], classes[kb]) + 1
                pairs += 1
    return {'b': b, 'k': k, 'chains': 1 << (k-1), 'classes': len(classes),
            'full_period_chains': (1 << (k-1)) if brute else 0,
            'tested_pairs_of_classes': pairs}

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    rows = [trial(b, k) for b in range(2, 17) for k in range(1, 17 if b == 2 else 7)]
    out = {key:sum(r[key] for r in rows) for key in ('chains','full_period_chains','tested_pairs_of_classes')}
    out['radices'] = [2,16]
    out['binary_by_level'] = [r['classes'] for r in rows if r['b']==2]
    print(json.dumps(out, indent=2))
