import os
import datetime
import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import certifi
from google.cloud import vision
from google.oauth2 import service_account
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
from sentence_transformers import SentenceTransformer

KEY_FILENAME="seventh-voltage-476902-k0-d69b983a29c8.json"


load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

import gensim.downloader as api
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Image Prompt Optimizer", layout="wide")
st.title("Image Prompt Optimizer")

with st.sidebar:
    select_model = st.selectbox("Model", ["dall-e-2", "dall-e-3"], 0)
    num_iterations = st.number_input("Iteration", value=10)
    num_samples = st.number_input("Samples per Iteration", value=2)

true_image = st.file_uploader("True Image", type=["png"])
init_prompt = st.text_area("Input initial prompt", value="man")


def _make_client()->vision.ImageAnnotatorClient:
    key_path=Path(__file__).with_name(KEY_FILENAME)
    creds=service_account.Credentials.from_service_account_file(str(key_path))
    return vision.ImageAnnotatorClient(credentials=creds)

def analyze_image(image_bytes:bytes=None):
    client=_make_client()
    image=vision.Image(content=image_bytes)
    features=[
        vision.Feature(type=vision.Feature.Type.LABEL_DETECTION),
        vision.Feature(type=vision.Feature.Type.OBJECT_LOCALIZATION),
        ]
    req=vision.AnnotateImageRequest(image=image,features=features)
    res=client.annotate_image(request=req)
    if res.error.message:
        raise RuntimeError(res.error.message)
    return {
        "labels":[(l.description,l.score) for l in (res.label_annotations or [])],
        "objects":[{"name":o.name,"score":o.score,"bbox":[(v.x,v.y) for v in o.bounding_poly.normalized_vertices]} for o in (res.localized_object_annotations or [])],
    }


def generate_images(in_model, in_prompt, in_num_samples):
    response = openai_client.images.generate(
        model=in_model,
        prompt=f"only {in_prompt}",
        n=in_num_samples,
        size="256x256"
    )
    return response

def generate_text(model, input, max_output_tokens=200, temperature=0.0):
    response = openai_client.responses.create(
        model=model,
        input=input,
        max_output_tokens=max_output_tokens,
        temperature=temperature
        )
    return response.output_text


_token_re = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

def encode_sentence(text, wv):
    toks = _token_re.findall((text or "").lower())
    vecs = [wv[t] for t in toks if t in wv.key_to_index]
    if not vecs:
        return None
    v = np.mean(np.stack(vecs, axis=0), axis=0).astype("float32")
    return v

def must_vec(text, wv):
    v = encode_sentence(text, wv)
    if v is None:
        raise ValueError(f"'{text}' の有効トークンが語彙に見つかりません。別の語にしてください。")
    return v

def sample_similar_words(wv, word, k, topn=10, temperature=1.0, already_sampled=None):
    import numpy as np
    already_sampled = set(already_sampled or [])
    words_scores = wv.most_similar(word, topn=topn*5)
    cand = [w for w, _ in words_scores if w not in already_sampled]
    if not cand:
        return []
    sims = np.array([wv.similarity(word, w) for w in cand], dtype=float)
    p = np.exp((sims - sims.max()) / max(1e-6, float(temperature)))
    p /= p.sum()
    n = min(int(k), len(cand))
    idx = np.random.choice(len(cand), size=n, replace=False, p=p)
    return [cand[i] for i in idx]


def main():
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    os.environ["GENSIM_DATA_DIR"] = os.path.abspath("./gensim-data")
    os.makedirs(os.environ["GENSIM_DATA_DIR"], exist_ok=True)

    wv = api.load("glove-wiki-gigaword-300")
    model = SentenceTransformer("colorfulscoop/sbert-base-ja")

    # 初期値プロンプトでの画像生成
    res_from_init_prompt = generate_images(in_model=select_model, in_prompt=init_prompt, in_num_samples=1)
    init_prompt_url = res_from_init_prompt.data[0].url
    init_img_bytes = requests.get(init_prompt_url).content
    os.makedirs("outputs",exist_ok=True)
    filename=f"outputs/{datetime.datetime.now().isoformat()}.png"
    with open(filename,"wb") as f:
        f.write(init_img_bytes)
    
    # 生成画像の分析（文字列作成）
    init_img_features = analyze_image(image_bytes=init_img_bytes)
    # print(init_img_features)
    init_img_mean_text = generate_text(model="gpt-4o", input=f"以下のjsonは画像の特徴を表しています．特徴を分析しどんな画像か一言で出力してください．```json{init_img_features}```")
    print(f"init_img_mean_text: {init_img_mean_text}")

    # 真値画像の分析（文字列作成）
    true_img_bytes = true_image.getvalue()
    true_img_features = analyze_image(image_bytes=true_img_bytes)
    # print(true_img_features)
    true_img_mean_text = generate_text(model="gpt-4o", input=f"以下のjsonは画像の特徴を表しています．特徴を分析しどんな画像か一言で出力してください．```json{true_img_features}```")
    print(f"true_img_mean_text: {true_img_mean_text}")

    # 初期値画像と真値画像の意味文字列のコサイン類似度を比較
    encoded_init_img_mean_text = model.encode(init_img_mean_text)
    encoded_true_img_mean_text = model.encode(true_img_mean_text)
    init_vs_true_score = cosine_similarity([encoded_init_img_mean_text], [encoded_true_img_mean_text])[0][0]
    print(f"init_vs_true_score: {init_vs_true_score}")

    col1, col2 = st.columns(2)
    with col1:
        st.code("true image", language="markdown")        
        st.image(true_img_bytes, caption=filename)
    with col2:
        st.code(init_prompt, language="markdown")
        st.image(init_img_bytes, caption=filename)
    st.metric(label="Cosine Similarity", value=f"{init_vs_true_score:.4f}")

    # 最適化
    optimized_prompt = init_prompt
    sample_words_list = []
    samples_accuracy_list = []

    for ite in range(num_iterations):
        print(f"======================================== iteration: {ite + 1} ========================================")

        # ベクトルをランダムにずらし，それぞれを単語に逆変換
        sample_words = sample_similar_words(wv=wv, word=optimized_prompt, k=num_samples, already_sampled=set(sample_words_list))

        for sample_word in sample_words:
            print(f"sample_word: {sample_word}")
            sample_words_list.append(sample_word)

            # それぞれの単語を入力として画像を生成
            res_from_sample_word = generate_images(in_model=select_model, in_prompt=sample_word, in_num_samples=1)
            sample_word_url = res_from_sample_word.data[0].url
            sample_word_img_bytes = requests.get(sample_word_url).content
            sample_word_img_features = analyze_image(image_bytes=sample_word_img_bytes)
            sample_word_img_mean_text = generate_text(model="gpt-4o", input=f"以下のjsonは画像の特徴を表しています．特徴を分析しどんな画像か一言で出力してください．```json{sample_word_img_features}```")
            print(f"sample_word_img_mean_text: {sample_word_img_mean_text}")
            
            encoded_sample_word_img_mean_text = model.encode(sample_word_img_mean_text)
            accuracy = cosine_similarity([encoded_sample_word_img_mean_text], [encoded_true_img_mean_text])[0][0]
            samples_accuracy_list.append(accuracy)
            print(f"samples_accuracy: {accuracy}")
        
        best_idx = np.argmax(samples_accuracy_list)
        optimized_prompt = sample_words_list[best_idx]
        print(f"Select word: {optimized_prompt}")
    
    # 結果出力
    res_from_optimized_prompt = generate_images(in_model=select_model, in_prompt=optimized_prompt, in_num_samples=1)
    optimized_prompt_url = res_from_optimized_prompt.data[0].url
    optimized_img_bytes = requests.get(optimized_prompt_url).content
    os.makedirs("outputs",exist_ok=True)
    filename=f"outputs/optimized_{datetime.datetime.now().isoformat()}.png"
    with open(filename,"wb") as f:
        f.write(optimized_img_bytes)


    optimized_img_features = analyze_image(image_bytes=optimized_img_bytes)
    # print(optimized_img_features)
    optimized_img_mean_text = generate_text(model="gpt-4o", input=f"以下のjsonは画像の特徴を表しています．特徴を分析しどんな画像か一言で出力してください．```json{optimized_img_features}```")
    print(f"optimized_img_mean_text: {optimized_img_mean_text}")

    # 推定値画像と真値画像の意味文字列のコサイン類似度を比較
    encoded_optimized_img_mean_text = model.encode(optimized_img_mean_text)
    optimized_vs_true_score = cosine_similarity([encoded_optimized_img_mean_text], [encoded_true_img_mean_text])[0][0]
    print(f"optimized_vs_true_score: {optimized_vs_true_score}")

    # 画像を出力
    col1, col2 = st.columns(2)
    with col1:
        st.code("true image", language="markdown")
        st.image(true_img_bytes, caption=filename)
    with col2:
        st.code(optimized_prompt, language="markdown")
        st.image(optimized_img_bytes, caption=filename)
    st.metric(label="Cosine Similarity", value=f"{optimized_vs_true_score:.4f}")

if st.button("Optimization"):
    main()