import re
import json
import os
from collections import defaultdict

def main():
    # File paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_path = os.path.join(base_dir, "..", "data", "train_corpus.txt")
    save_path = os.path.join(base_dir, "bpe_merges.json")
    
    print(f"Reading corpus from {corpus_path}...")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    print(f"Corpus size: {len(text.encode('utf-8')):,} bytes, {len(text):,} chars")
    
    # BPE target vocabulary size
    vocab_size = 2048
    num_merges = vocab_size - 256
    print(f"Training BPE to vocabulary size {vocab_size} ({num_merges} merges)...")
    
    # Regex pattern to split text into words/tokens
    # \w matches unicode letters, digits, and underscore
    pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\w\s]+|\s+(?!\S)|\s+")
    words = pat.findall(text)
    print(f"Split corpus into {len(words):,} word-like segments.")
    
    # Count frequencies of word segments
    word_counts = defaultdict(int)
    for w in words:
        word_counts[w] += 1
    print(f"Found {len(word_counts):,} unique word-like segments.")
    
    # Initialize word_ids: mapping each unique segment to its sequence of byte integers
    word_ids = {w: list(w.encode("utf-8")) for w in word_counts}
    
    merges = {}
    
    for step in range(num_merges):
        # Count frequencies of consecutive pairs of tokens across all word segments
        pair_counts = defaultdict(int)
        for w, count in word_counts.items():
            ids = word_ids[w]
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += count
                
        if not pair_counts:
            print("No more pairs to merge. Stopping early.")
            break
            
        # Get the most frequent pair
        best_pair = max(pair_counts, key=pair_counts.get)
        new_token = 256 + step
        merges[best_pair] = new_token
        
        # Update word_ids by replacing occurrences of best_pair with new_token
        for w in word_ids:
            ids = word_ids[w]
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == best_pair[0] and ids[i+1] == best_pair[1]:
                    new_ids.append(new_token)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            word_ids[w] = new_ids
            
        if (step + 1) % 200 == 0 or step == num_merges - 1:
            # Try to decode the merged pair for logging representation
            try:
                pair_bytes = bytes([best_pair[0], best_pair[1]])
                repr_str = pair_bytes.decode('utf-8', errors='replace')
            except Exception:
                repr_str = str(best_pair)
            print(f"Merge {step+1:4d}/{num_merges}: {best_pair} -> {new_token} (freq: {pair_counts[best_pair]:8d})")
            
    # Serialize merges (convert keys to string "token1,token2")
    serialized_merges = {f"{p[0]},{p[1]}": child for p, child in merges.items()}
    with open(save_path, "w") as f:
        json.dump({"merges": serialized_merges}, f)
        
    print(f"Saved {len(merges)} merges to {save_path}")
    
    # Calculate compression ratio on the whole corpus
    total_tokens = 0
    for w, count in word_counts.items():
        total_tokens += len(word_ids[w]) * count
    orig_bytes = len(text.encode("utf-8"))
    print(f"Original corpus: {orig_bytes:,} bytes")
    print(f"BPE Tokenized:  {total_tokens:,} tokens")
    print(f"Compression ratio: {orig_bytes / total_tokens:.3f}x")

if __name__ == "__main__":
    main()
