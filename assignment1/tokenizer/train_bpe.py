from itertools import pairwise
import regex as re
from collections import Counter, defaultdict
from cs336_basics.common.constants import PAT, ENCODE_FORMAT
from cs336_basics.tokenizer.chunking import find_chunk_boundaries


def train_bpe(input_path : str, 
              vocab_size: int, 
              special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]: 

    # data validation 
    if vocab_size < 256 + len(special_tokens):
        raise("Invalid vocab size")

    desired_chunk_nums = 16
    
    # Return 
    # vocab:dict[tokenId, bytes]; merges:list[tuple[bytes, bytes]]
    vocabs = {i : bytes([i]) for i in range(256)} # basic utf-8
    
    index = 256 

    for special_token in special_tokens:
        vocabs[index] = special_token.encode(ENCODE_FORMAT)
        index += 1

    normal_seqs_counter = Counter()

    with open(input_path, 'rb') as f: 
        boundaries = find_chunk_boundaries(f, desired_chunk_nums, b"<|endoftext|>")
        
        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
        
            normal_seqs_counter.update(pre_tokenize_content(chunk, special_tokens))

    available_size = vocab_size - index

    merges = merge(normal_seqs_counter, available_size, index, vocabs)

    return vocabs, merges

def init_pair_count(seqs_counter: Counter[tuple[bytes, ...]]): 
    pair_count = Counter() 
    pair_seq_inverted_index = defaultdict(set)
    for seq, freq in seqs_counter.items():
        for pair in pairwise(seq):
            pair_count[pair] += freq 
            pair_seq_inverted_index[pair].add(seq)
    return pair_count, pair_seq_inverted_index

def merge(seqs_counter: Counter[tuple[bytes, ...]], available_size: int, index: int, vocabs: dict[int, bytes]):

    merges = []
    pair_count, pair_seq_inverted_index = init_pair_count(seqs_counter)

    for _ in range(available_size):

        if not pair_count:
            break

        # Find the most appear pair, if tie, find the bigger one 
        best_pair, _ = max(pair_count.items(), key=lambda item: (item[1], item[0]))

        # Replace the existing seqs 
        left, right = best_pair
        merged_token = left + right # Bytes plus is equal to concat
        
        merges.append(best_pair)
        vocabs[index] = merged_token
        index += 1
        # new_sequences_counter = Counter() 
        best_pair_seqs = pair_seq_inverted_index[best_pair].copy() 

        for seq in best_pair_seqs:
            freq = seqs_counter[seq]
            n = len(seq) 
            i = 0 
            buffer = None 

            while i < n: 
                if i + 1 < n and seq[i] == left and seq[i + 1] == right:
                    if buffer is None:
                        buffer = list(seq[:i])
                    buffer.append(merged_token)
                    i += 2
                else:
                    if buffer is not None:
                        buffer.append(seq[i])
                    i += 1

            # update seqs_counter, pair_counter, pair_seq_inverted_index 
            new_seq = tuple(buffer)
            seqs_counter[new_seq] += freq 
            del seqs_counter[seq]

            for pair in pairwise(new_seq):
                pair_count[pair] += freq
                pair_seq_inverted_index[pair].add(new_seq)
            for pair in pairwise(seq):
                pair_count[pair] -= freq 
                pair_seq_inverted_index[pair].discard(seq)
                if pair_count[pair] <= 0:
                    del pair_count[pair]
                    del pair_seq_inverted_index[pair]
    
    return merges


def pre_tokenize_content(content: str, special_tokens: list[str]):
    normal_sequences_counter = Counter()
    for is_special, piece in split_keep_special(content, special_tokens):
        if is_special:
            continue

        for m in re.finditer(PAT, piece):
            pretoken = m.group()
            byte_seq = tuple(bytes([b]) for b in pretoken.encode(ENCODE_FORMAT))
            normal_sequences_counter[byte_seq] += 1

    return normal_sequences_counter


def split_keep_special(content: str, special_tokens: list[str]):
    if not special_tokens:
        yield False, content
        return

    # 长的 token 放前面，避免短 token 抢先匹配
    special_pattern = "|".join(
        re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)
    )

    last = 0

    for m in re.finditer(special_pattern, content):
        start, end = m.span()

        if start > last:
            yield False, content[last:start]   # ordinary text

        yield True, content[start:end]         # special token
        last = end

    if last < len(content):
        yield False, content[last:]            # tail ordinary text

    