"""Prediction API routes"""
from fastapi import APIRouter
from app_state import get_model, get_tokenizer, get_explainer
import config
import torch
from pydantic import BaseModel
from typing import Optional

router = APIRouter(prefix="/api", tags=["预测"])


class PredictRequest(BaseModel):
    text: str
    explain: bool = False


class PredictResponse(BaseModel):
    text: str
    label: str
    confidence: float
    explanation: Optional[dict] = None


class AgentRequest(BaseModel):
    items: list[str]  # 多条评论
    explain: bool = False


class AgentResponse(BaseModel):
    total: int
    positive: int
    negative: int
    results: list[PredictResponse]
    summary: str


def _predict_single(text: str, explain: bool = False) -> PredictResponse:
    tokenizer = get_tokenizer()
    model = get_model()
    explainer = get_explainer()

    tokens = tokenizer.encode(text, config.SEQ_LEN)
    inp = torch.tensor([tokens], dtype=torch.long, device=config.DEVICE)

    with torch.no_grad():
        logits = model(inp)
        prob = torch.sigmoid(logits).item()

    label = "正面" if prob > 0.5 else "负面"
    confidence = round(prob if prob > 0.5 else 1 - prob, 4)

    resp = PredictResponse(text=text, label=label, confidence=confidence)
    if explain:
        resp.explanation = explainer.explain(text, label)
    return resp


@router.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    return _predict_single(req.text, req.explain)


@router.post("/agent/analyze", response_model=AgentResponse)
async def agent_analyze(req: AgentRequest):
    """Agent 模式：一次分析多条评论，返回统计摘要"""
    results = [_predict_single(t, req.explain) for t in req.items]
    pos = sum(1 for r in results if r.label == "正面")
    neg = len(results) - pos
    return AgentResponse(
        total=len(results),
        positive=pos,
        negative=neg,
        results=results,
        summary=f"{len(results)} 条评论：正面 {pos}，负面 {neg}，好评率 {pos/len(results)*100:.1f}%",
    )
