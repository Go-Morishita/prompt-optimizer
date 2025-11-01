# pip install gensim
import os, re
import numpy as np
import gensim.downloader as api

# 事前に ① の手順で証明書とキャッシュ設定を済ませておくと安定します
os.environ.setdefault("GENSIM_DATA_DIR", os.path.abspath("./gensim-data"))

wv = api.load("glove-wiki-gigaword-300")  # 300次元: 語彙込み
DIM = wv.vector_size

_token_re = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

def encode_sentence(text: str) -> np.ndarray | None:
    toks = _token_re.findall((text or "").lower())
    vecs = [wv[t] for t in toks if t in wv.key_to_index]
    if not vecs:
        return None
    v = np.mean(np.stack(vecs, axis=0), axis=0).astype("float32")
    return v

def l2norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v
    return v / n

def must_vec(text: str) -> np.ndarray:
    v = encode_sentence(text)
    if v is None:
        raise ValueError(f"'{text}' の有効トークンが語彙に見つかりません。別の語にしてください。")
    return v

def nearest_words(vec: np.ndarray, topn: int = 10):
    vec = l2norm(vec)
    return wv.similar_by_vector(vec, topn=topn)

# ===== 例: king - man + woman ≈ queen =====
v      = must_vec("king")
v_man  = must_vec("man")
v_woman= must_vec("woman")
print(v.shape)

v_mod = v - v_man + v_woman
v_mod = l2norm(v_mod)

for word, score in nearest_words(v_mod, topn=10):
    print(f"{word}\t{score:.3f}")
