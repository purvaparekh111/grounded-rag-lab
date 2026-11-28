"""Bounded process-local embedding cache keyed by complete text content."""
from collections import OrderedDict
from threading import RLock


class CachedEmbedder:
    def __init__(self, encode, max_entries=2048):
        if max_entries < 1:
            raise ValueError('Cache capacity must be positive.')
        self.encode=encode
        self.max_entries=max_entries
        self.cache=OrderedDict()
        self.lock=RLock()

    def __call__(self, texts):
        with self.lock:
            missing=list(dict.fromkeys(text for text in texts if text not in self.cache))
            # Keep this call's full batch even when it exceeds the LRU capacity.
            vectors={text:self.cache[text] for text in texts if text in self.cache}
            if missing:
                encoded=self.encode(missing)
                if len(encoded)!=len(missing) or not encoded or not encoded[0] or any(len(v)!=len(encoded[0]) for v in encoded):
                    raise ValueError('Embedding output does not match its input batch.')
                if vectors and len(next(iter(vectors.values())))!=len(encoded[0]):
                    raise ValueError('Embedding dimension changed within one cache.')
                vectors.update(zip(missing,encoded))
            for text in texts:
                self.cache[text]=vectors[text]
                self.cache.move_to_end(text)
                while len(self.cache)>self.max_entries:self.cache.popitem(last=False)
            return [list(vectors[text]) for text in texts]
