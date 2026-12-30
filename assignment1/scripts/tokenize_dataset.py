import numpy as np
import os 
import time 
from typing import Any
from cs336_basics.tokenizer.tokenizer import Tokenizer


def tokenize_dataset(text_input_path : str, tokenization_output_path : str, 
                     vocab_filepath : str, merges_filepath : str, special_tokens : list[str] | None = None,
                     flush_buffer_size : int = 100000) -> dict[str, Any]:
    # statistical data
    start_time = time.perf_counter()
    total_tokens = 0
    total_bytes = os.path.getsize(text_input_path)
    elapsed_time = 0
    tokenizer = Tokenizer.from_files(vocab_filepath, merges_filepath, special_tokens) 

    buffer = np.empty(flush_buffer_size, dtype='uint16')
    index = 0

    with (
        open (text_input_path, 'r', encoding= 'utf-8') as fin,
        open (tokenization_output_path, 'wb') as fout,
    ):
    
        for token_id in tokenizer.encode_iterable(fin):
            buffer[index] = token_id
            index += 1 
            total_tokens += 1
            if index >= flush_buffer_size:
                buffer.tofile(fout)
                index = 0
        if index != 0: 
            buffer[:index].tofile(fout) 
    

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    return {
        "total_bytes": total_bytes,
        "total_tokens": total_tokens, 
        "elapsed_time": elapsed_time
    }

if __name__ == "__main__":
    text_input_path = 'tests/fixtures/tinystories_sample.txt'
    tokenization_output_path = 'data/output/tinystories_sample.bin'
    vocab_filepath = 'data/output/tinystories_bpe_vocabs.json'
    merges_filepath = 'data/output/tinystories_bpe_merges.json'
    special_tokens = ['<|endoftext|>']
    result = tokenize_dataset(text_input_path,
                     tokenization_output_path,
                     vocab_filepath,
                     merges_filepath,
                     special_tokens,
                     100)

    tokens = np.memmap(tokenization_output_path, dtype=np.uint16, mode='r')
    assert tokens.size == result.get("total_tokens")
    tokenizer = Tokenizer.from_files(vocab_filepath, merges_filepath, special_tokens)
    decoded_text = tokenizer.decode(tokens) 

    with open(text_input_path, mode='r', encoding='utf-8') as f: 
        content = f.read() 
    assert content == decoded_text
    print(f"execution finished {result}")