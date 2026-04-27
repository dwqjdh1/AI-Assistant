import os
import numpy as np
from openai import OpenAI


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_MODEL = "text-embedding-v4"


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)
    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )


def get_embeddings(client, texts):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def main():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("没有读取到环境变量 DASHSCOPE_API_KEY")

    client = OpenAI(
        api_key=api_key,
        base_url=DASHSCOPE_BASE_URL,
    )

    texts = [
        "我喜欢自然语言处理，尤其是大语言模型。",
        "大模型可以完成文本生成、摘要和问答任务。",
        "今天学校食堂的红烧肉很好吃。",
        "语义向量可以用来计算两个句子的相似度。",
    ]

    print("正在获取句向量...")
    embeddings = get_embeddings(client, texts)
    print(f"获取到 {len(embeddings)} 个向量，维度: {len(embeddings[0])}")
    print()

    print("===== 两两相似度计算 =====")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            print(f"句子 {i+1} 与 句子 {j+1} 相似度: {sim:.4f}")
            print(f"  [{i+1}] {texts[i]}")
            print(f"  [{j+1}] {texts[j]}")
            print()

    query = "语义向量有哪些作用"
    print(f"===== 查找与 '{query}' 最相似的句子 =====")
    query_embedding = get_embeddings(client, [query])[0]

    best_index = 0
    best_score = -1
    for idx, emb in enumerate(embeddings):
        score = cosine_similarity(query_embedding, emb)
        print(f"与句子 {idx+1} 相似度: {score:.4f} -> {texts[idx]}")
        if score > best_score:
            best_score = score
            best_index = idx

    print()
    print(f"最相似的句子是第 {best_index+1} 句 (相似度 {best_score:.4f}):")
    print(f"  {texts[best_index]}")


if __name__ == "__main__":
    main()
