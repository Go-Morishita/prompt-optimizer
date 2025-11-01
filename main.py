import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Prompt Optimizer", layout="wide")
st.title("Prompt Optimizer")

with st.sidebar:
    select_model = st.selectbox("Model", ["gpt-4o-mini"], 0)
    num_max_tokens = st.number_input("Max tokens", value=400)
    input_temperature = st.number_input("Temperature", value=0.0)
    num_iterations = st.number_input("Iteration", value=10)
    num_samples_per_iter = st.number_input("Samples per Iteration", value=2)

true_text = st.text_area("Input true result", value="朝日がゆっくりと地平線から顔を出す。街はまだ静かで、聞こえるのは鳥のさえずりと、遠くで走る電車の音だけだ。パン屋の煙突からは白い湯気が立ち上り、焼きたての香ばしい匂いが風に乗って漂ってくる。眠そうな犬が道の端で伸びをして、やがて飼い主に連れられて歩き出した。")
init_prompt = st.text_area("Input initial prompt", value="短いお話を考えてください。")


def generate_analyzed_prompt(result_texts, accuracies):

    def to_float(x):
        try:
            if hasattr(x, "item"):
                return float(x.item())
            v = x
            while isinstance(v, (list, tuple)) and len(v) > 0:
                v = v[0]
            return float(v)
        except Exception:
            return 0.0

    def squash_text(t, limit=280):
        one = " ".join((t or "").split())
        return one if len(one) <= limit else (one[:limit-3] + "...")

    if "all_texts" not in st.session_state:
        st.session_state["all_texts"] = []
    if result_texts:
        st.session_state["all_texts"].extend(result_texts)

    all_texts = st.session_state["all_texts"]

    N = min(len(all_texts), len(accuracies))
    pairs = []
    for i in range(N):
        pairs.append((squash_text(all_texts[i]), to_float(accuracies[i])))

    pairs.sort(key=lambda x: x[1], reverse=True)
    top_pairs = pairs[:4]

    ranked_block = "(no samples)" if not top_pairs else "\n".join(
        f"{i}. score={score:.4f} | text={text}"
        for i, (text, score) in enumerate(top_pairs, start=1)
    )

    prompt = (
        "あなたはプロンプト最適化の専門家です。以下の『全履歴の候補出力とその評価(0〜1)』を参考に、"
        "隠された目標文に意味的に最も近い出力を安定して得るための“短く具体的なプロンプト本文”を"
        "日本語で1つだけ作成してください。目標文そのものや要約には触れないでください。\n"
        "評価が1より小さい場合は，現状の評価が高い結果の情報を採用しすぎず，さらに評価値が高くなるプロンプトを傾向から考察してください．"
        "—\n"
        "全履歴の候補出力（高→低）:\n"
        f"{ranked_block}\n"
        "—\n"
        "要件:\n"
        "・引用符/コードブロック/見出し/箇条書きは禁止\n"
        "・出力は短くする指令を入れてください\n"
        "出力は“プロンプト本文のみ”。"
    )
    return prompt


def generate_text(model, input, max_output_tokens=1000, temperature=0.0):
    response = client.responses.create(
        model=model,
        input=input,
        max_output_tokens=max_output_tokens,
        temperature=temperature
        )
    return response.output_text

def main():
    model = SentenceTransformer("colorfulscoop/sbert-base-ja")

    optimized_prompt = init_prompt
    accuracies = []
    true_embedding = model.encode(true_text)

    for ite in range(num_iterations):
        result_texts = []
        print(f"==================== iteration: {ite + 1} ====================")
        for _ in range(num_samples_per_iter):
            output = generate_text(select_model, optimized_prompt, num_max_tokens, input_temperature)
            print("[Output]")
            print(output)
            result_texts.append(output)
            embedding = model.encode(output)
            score = cosine_similarity([embedding], [true_embedding])
            accuracies.append(score)
            print("[Score]")
            print(score)
        
        analyzed_prompt = generate_analyzed_prompt(result_texts, accuracies)
        optimized_prompt = generate_text("gpt-4o", analyzed_prompt)
        print("[Prompt]")
        print(optimized_prompt)

    result_text_from_init_prompt = generate_text(select_model, init_prompt)
    init_embedding = model.encode(result_text_from_init_prompt)
    init_score = float(cosine_similarity([init_embedding], [true_embedding])[0][0])

    st.markdown("## Initial Prompt")
    st.code(init_prompt, language="markdown")

    st.markdown("## Output from Initial Prompt")
    st.code(result_text_from_init_prompt, language="markdown")

    st.metric(label="Cosine Similarity (Initial)", value=f"{init_score:.4f}")

    result_text_from_optimized_prompt = generate_text(select_model, optimized_prompt)
    opt_embedding = model.encode(result_text_from_optimized_prompt)
    opt_score = float(cosine_similarity([opt_embedding], [true_embedding])[0][0])

    st.markdown("## Optimized Prompt")
    st.code(optimized_prompt, language="markdown")

    st.markdown("## Output from Optimized Prompt")
    st.code(result_text_from_optimized_prompt, language="markdown")

    st.metric(label="Cosine Similarity (Optimized)", value=f"{opt_score:.4f}")

if st.button("Optimization"):
    main()