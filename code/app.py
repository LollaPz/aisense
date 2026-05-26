"""AISense — AI 评论情感分析引擎
FastAPI + GRU + RAG Explain + Agent API + K8s Ready
"""
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

from tokenizer import JiebaTokenizer
from model import ReviewAnalyzeModel
from core.explainer import Explainer
import config
import app_state

# ---------- 加载模型 ----------
tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / "vocab.txt")

model = ReviewAnalyzeModel(
    vocab_size=tokenizer.vocab_size,
    padding_idx=tokenizer.pad_token_index,
)
model.load_state_dict(
    torch.load(config.MODELS_DIR / "model.pt", map_location="cpu", weights_only=True)
)
model.eval()

explainer = Explainer()
app_state.init(tokenizer, model, explainer)

# ---------- FastAPI ----------
app = FastAPI(
    title="AISense",
    version="2.0",
    description="AI 评论情感分析引擎 — FastAPI + GRU + RAG Explain + Agent API",
)

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# ---------- 注册路由 ----------
from api.predict import router as predict_router
from api.upload import router as upload_router
from api.health import router as health_router

app.include_router(predict_router)
app.include_router(upload_router)
app.include_router(health_router)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
