import json

def save_tokenizer_data(vocabs : dict[int, bytes], merges : list[tuple[bytes, bytes]], vocabs_file_path : str, merges_file_path : str):
    vocabs_to_save = {
        str(token_id): token_bytes.hex()
        for token_id, token_bytes in vocabs.items()
    }

    # 2. 转换 merges
    merges_to_save = [
        [left.hex(), right.hex()]
        for left, right in merges
    ]

            
    with open(vocabs_file_path, 'w', encoding='utf-8') as f:
        # 使用 indent=2 让保存的 JSON 文件格式更美观易读
        json.dump(vocabs_to_save, f, indent=2)
    
    with open(merges_file_path, 'w', encoding='utf-8') as f:
        # 使用 indent=2 让保存的 JSON 文件格式更美观易读
        json.dump(merges_to_save, f, indent=2)

    print(f"数据已成功保存至 {vocabs_file_path} and {merges_file_path}")


def load_tokenizer_data(vocabs_file_path: str, merges_file_path : str):
    with open(vocabs_file_path, 'r', encoding='utf-8') as f:
        vocabs_data = json.load(f)
    with open(merges_file_path, 'r', encoding='utf-8') as f:
        merges_data = json.load(f)

    # 1. 还原 vocab: str -> int, hex str -> bytes
    vocabs_loaded = {
        int(token_id): bytes.fromhex(hex_str)
        for token_id, hex_str in vocabs_data.items()
    }

    # 2. 还原 merges: hex str -> bytes, list -> tuple
    merges_loaded = [
        (bytes.fromhex(left_hex), bytes.fromhex(right_hex))
        for left_hex, right_hex in merges_data
    ]

    return vocabs_loaded, merges_loaded