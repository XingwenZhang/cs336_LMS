from cs336_basics.tokenizer.train_bpe import train_bpe
from cs336_basics.tokenizer.serialization import save_tokenizer_data

def train_bpe_tinystories(input_path = '../../data/TinyStoriesV2-GPT4-train.txt', 
                          vocabs_output_path = '../../output/vocabs/', 
                          merges_output_path = '../../output/merges/',
                          vocab_size = 10000, 
                          special_tokens = None):
    if special_tokens is None:
        special_tokens = ["<|endoftext|>"]

    vocabs, merges = train_bpe(input_path, vocab_size, special_tokens)
    save_tokenizer_data(vocabs, merges, vocabs_output_path, merges_output_path)
    return vocabs, merges


if __name__ == "__main__":
    train_bpe_tinystories('/Users/xingwen/work/courses/cs336/assignment1-basics/tests/fixtures/tinystories_sample.txt',
                          '/Users/xingwen/work/courses/cs336/assignment1-basics/data/output/tinystories_bpe_vocabs.json',
                          '/Users/xingwen/work/courses/cs336/assignment1-basics/data/output/tinystories_bpe_merges.json')
    print("execution finished")
