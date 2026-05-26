"""Batch upload + export API"""
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
import io
import csv
import pandas as pd
from app_state import get_model, get_tokenizer
import config
import torch

router = APIRouter(prefix="/api/upload", tags=["批量处理"])


@router.post("/csv")
async def upload_csv(file: UploadFile = File(...)):
    """上传 CSV/Excel 批量预测，返回结果文件"""
    tokenizer = get_tokenizer()
    model = get_model()

    content = await file.read()
    filename = file.filename or "data"

    if filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    else:
        df = pd.read_csv(io.BytesIO(content), encoding="utf-8")

    # 找文本列
    text_col = None
    for col in ["review", "text", "评论", "内容", "comment"]:
        if col in df.columns:
            text_col = col
            break
    if text_col is None:
        text_col = df.columns[0]

    texts = df[text_col].astype(str).tolist()
    results = []

    for text in texts:
        tokens = tokenizer.encode(text, config.SEQ_LEN)
        inp = torch.tensor([tokens], dtype=torch.long, device=config.DEVICE)
        with torch.no_grad():
            prob = torch.sigmoid(model(inp)).item()
        label = "正面" if prob > 0.5 else "负面"
        conf = round(prob if prob > 0.5 else 1 - prob, 4)
        results.append({"text": text, "label": label, "confidence": conf})

    # 写入 CSV 到内存
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["text", "label", "confidence"])
    writer.writeheader()
    writer.writerows(results)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=result.csv"},
    )
