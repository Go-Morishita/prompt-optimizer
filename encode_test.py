from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("colorfulscoop/sbert-base-ja")

text1 = "こんにちは"
text2 = "こんばんは"
text3 = "おはよう"

en_text1 = model.encode(text1)
print(f"en_text1.shape: {en_text1.shape}")
en_text2 = model.encode(text2)
print(f"en_text2.shape: {en_text2.shape}")
en_text3 = model.encode(text3)
print(f"en_text3.shape: {en_text3.shape}")
print(en_text3)

text1_text2 = cosine_similarity([en_text1], [en_text2])
print(f"{text1}, {text2}: {text1_text2}")
text1_text3 = cosine_similarity([en_text1], [en_text3])
print(f"{text1}, {text3}: {text1_text3}")
text2_text3 = cosine_similarity([en_text2], [en_text3])
print(f"{text2}, {text3}: {text2_text3}")