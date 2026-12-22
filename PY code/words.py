"""Common English words that start with the letters spelled so far."""
from functools import lru_cache

HOW_MANY = 4
LEFT_OUT = ('fuck', 'shit', 'bitch', 'cunt', 'nigg', 'fag', 'slut', 'whore', 'porn')


@lru_cache(maxsize=1)
def common_words():
    from wordfreq import top_n_list   # slow to load, so only when needed
    words = top_n_list('en', 30000)
    return [w.upper() for w in words if w.isascii() and w.isalpha() and not w.startswith(LEFT_OUT)]


def suggest(start):
    start = start.upper()
    if not start.isalpha():
        return []
    longer = (w for w in common_words() if w.startswith(start) and len(w) > max(len(start), 2))
    return [w for _, w in zip(range(HOW_MANY), longer)]
