import json
import os
import re

class BPETokenizer:
    def __init__(self, merges_path):
        self.vocab_size = 2048
        
        # Load merges
        if os.path.exists(merges_path):
            with open(merges_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Keys in json are strings "token1,token2". Convert back to tuples of ints.
            self.merges = {}
            for k, v in data["merges"].items():
                p1, p2 = map(int, k.split(","))
                self.merges[(p1, p2)] = v
        else:
            self.merges = {}
            
        # Reconstruct vocab mapping token ID -> bytes
        self.vocab = {i: bytes([i]) for i in range(256)}
        # Merges are saved in order of creation, so sorting by value ensures we rebuild correctly
        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        for (p1, p2), child in sorted_merges:
            self.vocab[child] = self.vocab[p1] + self.vocab[p2]
            
        # Word split pattern matching English words, numbers, punctuation, spaces, and other unicode blocks (like Hindi)
        self.pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\w\s]+|\s+(?!\S)|\s+")
        self.cache = {}

    def _encode_word(self, word):
        if word in self.cache:
            return self.cache[word]
            
        # Initialize tokens with raw byte values
        tokens = list(word.encode("utf-8"))
        while len(tokens) >= 2:
            # Find all adjacent pairs
            pairs = zip(tokens, tokens[1:])
            # Find the pair with the lowest rank/value in merges
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float('inf')))
            if best_pair not in self.merges:
                break # no more merges can be applied
                
            # Merge the best pair
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                    new_tokens.append(self.merges[best_pair])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
            
        self.cache[word] = tokens
        return tokens

    def encode(self, text):
        words = self.pat.findall(text)
        ids = []
        for w in words:
            ids.extend(self._encode_word(w))
        return ids

    def decode(self, ids):
        raw_bytes = bytearray()
        for idx in ids:
            if idx in self.vocab:
                raw_bytes.extend(self.vocab[idx])
        return raw_bytes.decode("utf-8", errors="replace")


def load(path=None):
    """Return the tokenizer used by train.py and evaluate.py."""
    if path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base_dir, "bpe_merges.json")
    return BPETokenizer(path)
