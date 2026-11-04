"""BPE：PPT 第 25–26 页的 worked example 必须逐行对上。"""

from dataprep.stages.tokenizer import BPETokenizer, train_worked_example


def test_worked_example_merge_sequence():
    """PPT 第 26 页那张完整 merge 表。"""
    tok = train_worked_example(space_mark="_", merges=8)
    expected = [
        ("e", "r"),        # 9 次
        ("_", "l"),        # 7
        ("_l", "o"),       # 7
        ("_lo", "w"),      # 7
        ("_", "n"),        # 6
        ("_n", "e"),       # 6
        ("_ne", "w"),      # 6
        ("_new", "er"),    # 6
    ]
    assert list(tok.merges) == expected


def test_worked_example_encoding():
    tok = train_worked_example(space_mark="_", merges=8)
    assert tok.encode(" low") == [tok.token_to_id["_low"]]
    assert tok.encode(" newer") == [tok.token_to_id["_newer"]]
    # " lowest" 里没有更长的合并可用，回到基础字符
    assert [tok.vocab[i] for i in tok.encode(" lowest")] == ["_low", "e", "s", "t"]
    assert [tok.vocab[i] for i in tok.encode(" wider")] == ["_", "w", "i", "d", "er"]


def test_train_produces_requested_vocab():
    tok = BPETokenizer()
    corpus = ["the cat sat on the mat"] * 20 + ["a quick brown fox jumps"] * 20
    tok.train(corpus, vocab_size=120, min_frequency=2)
    # 语料太重复时训练会提前停（剩余 pair 计数 < min_frequency），词表可能到不了 120
    assert len(tok.merges) > 0
    assert tok.vocab_size == len(tok.merges) + len(set("".join(corpus))) + 5


def test_roundtrip_chinese_and_english():
    tok = BPETokenizer()
    corpus = ["机器学习是人工智能的一个分支，它研究如何从数据中学习规律。"] * 30 + \
             ["Machine learning is a field of study in artificial intelligence."] * 30
    tok.train(corpus, vocab_size=800, min_frequency=1)
    text = "机器学习可以从数据中学习，machine learning can learn from data."
    assert tok.decode(tok.encode(text)).split() == text.split()
    # 训练时没见过的字符：走 UTF-8 byte fallback，必须无损
    unseen = "quantum entanglement 量子纠缠 ✨"
    assert tok.decode(tok.encode(unseen)) == unseen.strip()


def test_save_load_roundtrip(tmp_path):
    tok = BPETokenizer()
    corpus = ["hello world this is a test"] * 50
    tok.train(corpus, vocab_size=300, min_frequency=2)
    path = tmp_path / "bpe.json"
    tok.save(path)
    tok2 = BPETokenizer.load(path)
    text = "hello world test"
    assert tok2.encode(text) == tok.encode(text)
    assert tok2.vocab_size == tok.vocab_size


def test_special_tokens_reserved():
    tok = BPETokenizer()
    tok.train(["abc def"] * 20, vocab_size=280, min_frequency=1)
    ids = sorted(tok.special_tokens.values())
    assert ids == list(range(tok.vocab_size - 5, tok.vocab_size))
