# AISense — AI 情感分析引擎

GRU + FastAPI + RAG Explain + Agent API + K8s Ready

## 架构

```
Embedding → GRU → Linear → Sigmoid → 正面 / 负面
        ↓
RAG Explainer → 关键词提取 → 可解释推理
        ↓
Agent API → 批量分析 + 统计摘要
```

## 快速启动

```bash
cd code
pip install -r requirements.txt   # 或看 pyproject.toml
python app.py                     # http://localhost:8001
```

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 界面 |
| `/api/predict` | POST | 单条预测 + RAG 解释 |
| `/api/agent/analyze` | POST | Agent 批量分析 |
| `/api/upload/csv` | POST | CSV/Excel 批量预测 |
| `/health` | GET | 健康检查 |
| `/ready` | GET | K8s 就绪探针 |
| `/metrics` | GET | 模型指标 |
| `/docs` | GET | OpenAPI 文档 |

## 项目结构

```
code/
├── app.py              # FastAPI 主入口
├── app_state.py        # 共享状态
├── config.py           # 配置
├── tokenizer.py        # Jieba 分词器
├── model.py            # GRU 模型定义
├── dataset.py          # 数据加载
├── process.py          # 数据预处理
├── train.py            # 训练
├── evaluate.py         # 评估
├── predict.py          # 命令行预测
├── api/
│   ├── __init__.py
│   ├── predict.py      # 预测 + Agent 路由
│   ├── upload.py       # 批量上传 + 导出
│   └── health.py       # 健康检查 + 指标
├── core/
│   ├── __init__.py
│   └── explainer.py    # RAG 可解释推理
├── templates/
│   └── index.html      # 前端界面
└── static/             # 静态资源
```

## Docker

```bash
docker-compose up -d
```

## 训练

```bash
python process.py   # 数据预处理
python train.py     # 训练模型（20 epochs）
python evaluate.py  # 评估准确率（91.6%）
```
