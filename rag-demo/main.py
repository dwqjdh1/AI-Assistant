import os
import traceback
from pathlib import Path
import numpy as np
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from openai import OpenAI
import uvicorn


app = FastAPI()

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_MODEL = "text-embedding-v4"
CHAT_MODEL = "qwen-plus"
KNOWLEDGE_FILE = Path("knowledge.txt")

client = None
chunks = []
chunk_vectors = []


def get_client():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("没有读取到环境变量 DASHSCOPE_API_KEY")
    return OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)


def load_knowledge():
    text = KNOWLEDGE_FILE.read_text(encoding="utf-8")
    chunks = []
    for block in text.split("\n\n"):
        chunk = block.strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def get_embeddings(client, texts):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)
    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )


def search_knowledge(query, chunks, chunk_vectors, top_k=3):
    query_vector = get_embeddings(client, [query])[0]

    scored_chunks = []
    for chunk, chunk_vector in zip(chunks, chunk_vectors):
        score = cosine_similarity(query_vector, chunk_vector)
        scored_chunks.append((float(score), chunk))

    scored_chunks.sort(reverse=True, key=lambda item: item[0])
    return scored_chunks[:top_k]


def answer_with_rag(query, search_results):
    context_parts = []
    for index, (score, chunk) in enumerate(search_results, start=1):
        context_parts.append(f"[资料{index}，相似度 {score:.4f}]\n{chunk}")

    context = "\n\n".join(context_parts)

    system_prompt = """
你是企业智能客服。
你必须根据企业知识库资料回答用户问题。
如果资料中没有答案，请说明“知识库中暂未找到相关信息，需要人工客服进一步处理”。
回答要礼貌、简洁、专业，不要编造资料中没有的信息。
"""

    user_prompt = f"""
请根据下面的企业知识库资料回答用户问题。

企业知识库资料：
{context}

用户问题：
{query}
"""

    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return completion.choices[0].message.content


@app.on_event("startup")
async def startup_event():
    global client, chunks, chunk_vectors
    print("正在初始化 RAG 知识库...")
    client = get_client()
    chunks = load_knowledge()
    print(f"知识库片段数量: {len(chunks)}")
    chunk_vectors = get_embeddings(client, chunks)
    print(f"向量维度: {len(chunk_vectors[0])}")
    print("RAG 初始化完成！")


@app.post("/chat")
async def chat(request: Request):
    try:
        data = await request.json()
        query = data.get("message", "")

        if not query:
            return JSONResponse(status_code=400, content={"error": "消息不能为空"})

        search_results = search_knowledge(query, chunks, chunk_vectors, top_k=3)
        answer = answer_with_rag(query, search_results)

        return {"answer": answer}
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"ERROR: {error_detail}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "detail": error_detail}
        )


app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
