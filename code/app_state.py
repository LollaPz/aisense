"""Shared application state — loaded once, used across all API routes"""

_model = None
_tokenizer = None
_explainer = None


def init(tokenizer, model, explainer):
    global _tokenizer, _model, _explainer
    _tokenizer = tokenizer
    _model = model
    _explainer = explainer


def get_tokenizer():
    return _tokenizer


def get_model():
    return _model


def get_explainer():
    return _explainer
