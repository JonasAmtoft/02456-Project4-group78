from datasets import load_dataset

def get_fiqa_dataset(base_dir: str):
    ds = load_dataset("vibrantlabsai/fiqa", "main", cache_dir=base_dir)
    return ds

def get_squad_dataset(base_dir: str):
    ds = load_dataset("rajpurkar/squad", cache_dir=base_dir)
    return ds

def get_quora_dataset(base_dir: str, num_train: int = 10000, num_val: int = 1000, num_test: int = 1000):
    raw_ds = load_dataset("sentence-transformers/quora-duplicates", "pair", split="train", cache_dir=base_dir)
    raw_ds = raw_ds.shuffle(seed=42)
    total_needed = num_train + num_val + num_test
    subset = raw_ds.select(range(min(len(raw_ds), total_needed)))

    train_end = num_train
    val_end = num_train + num_val

    return {
        'train': subset.select(range(0, train_end)),
        'validation': subset.select(range(train_end, val_end)),
        'test': subset.select(range(val_end, len(subset))),
    }
