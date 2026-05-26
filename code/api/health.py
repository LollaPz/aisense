"""Health & metrics endpoints — K8s ready"""
from fastapi import APIRouter

router = APIRouter(tags=["运维"])


@router.get("/health")
async def health():
    return {"status": "healthy", "model": "loaded"}


@router.get("/ready")
async def ready():
    """K8s readiness probe"""
    return {"ready": True}


@router.get("/metrics")
async def metrics():
    """Prometheus-style metrics"""
    return {
        "model_type": "GRU",
        "framework": "PyTorch",
        "vocab_size": 61136,
        "embedding_dim": 200,
        "hidden_dim": 128,
        "device": "cpu",
    }
