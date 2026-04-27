import os
import traceback
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from openai import OpenAI
import uvicorn


app = FastAPI()

QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_CHAT_MODEL = "qwen-plus"

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_CHAT_MODEL = "deepseek-chat"


def get_qwen_client():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("没有读取到环境变量 DASHSCOPE_API_KEY。请在环境变量中配置它。")
    return OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)


def get_deepseek_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("没有读取到环境变量 DEEPSEEK_API_KEY。请在环境变量中配置它。")
    return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


@app.post("/chat")
async def chat(request: Request):
    try:
        data = await request.json()
        message = data.get("message", "")
        model = data.get("model", "qwen")

        if model == "deepseek":
            client = get_deepseek_client()
            chat_model = DEEPSEEK_CHAT_MODEL
        else:
            client = get_qwen_client()
            chat_model = QWEN_CHAT_MODEL

        completion = client.chat.completions.create(
            model=chat_model,
            messages=[
                {"role": "system", "content": "你是智能客服助手，回答要准确、简洁、专业。"},
                {"role": "user", "content": message},
            ],
            temperature=0.3,
        )

        answer = completion.choices[0].message.content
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
