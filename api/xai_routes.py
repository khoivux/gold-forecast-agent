"""
FastAPI Explanation API — M2 endpoints.

Endpoints:
  POST /predict          → Prediction only
  POST /explain          → Prediction + Context + Evidence (JSON)
  POST /explain/natural  → Prediction + Context + Natural Language (via LLM)
  GET  /health           → Health check

M1 Agent sẽ gọi các endpoints này qua tool bindings.

Ref: final_document.md §11 M2 Week 6
"""

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

from models.predict import GoldPredictor
from xai.shap_explainer import SHAPExplainer
from xai.context_engine import ContextEngine
from xai.explanation import ExplanationGenerator
from xai.llm_explanation import LLMExplanationGenerator, generate_template_explanation

app = FastAPI(
    title="Gold XAI API — Member 2",
    description="Prediction + Context-level Explanation API",
    version="1.0.0",
)

# ── Global instances (initialized on startup) ──
predictor = None
explanation_generator = None
llm_generator = None


class FeaturesInput(BaseModel):
    """Input schema: market features tại thời điểm hiện tại."""
    dxy_return_24h: float
    dxy_momentum_7d: float = 0.0
    us10y_yield_change: float
    vix_change: float
    sp500_return_24h: float = 0.0
    gold_rsi_14: float = 50.0
    gold_momentum_7d: float = 0.0
    oil_return_24h: float = 0.0


class PredictionResponse(BaseModel):
    expected_return: float
    direction: str
    horizon: str
    model_version: str
    algorithm: str


@app.on_event("startup")
def startup():
    """Load model + initialize pipeline on server start."""
    global predictor, explanation_generator, llm_generator

    predictor = GoldPredictor("saved_models/xgboost_best.joblib", model_version="v3")
    shap_exp = SHAPExplainer(predictor.model)
    context_engine = ContextEngine()
    explanation_generator = ExplanationGenerator(predictor, shap_exp, context_engine)

    try:
        llm_generator = LLMExplanationGenerator()
    except Exception:
        llm_generator = None  # Fallback to template


@app.post("/predict", response_model=PredictionResponse)
def predict(features: FeaturesInput):
    """Prediction only — trả về expected return + direction."""
    X = pd.DataFrame([features.model_dump()])
    result = predictor.predict(X)
    return result


@app.post("/explain")
def explain(features: FeaturesInput):
    """
    Full explanation — JSON Explanation Object.
    Chứa: prediction, contexts, evidence, uncertainty.
    """
    X = pd.DataFrame([features.model_dump()])
    explanation = explanation_generator.generate(X, drift_status="unknown")
    return explanation


@app.post("/explain/natural")
def explain_natural(features: FeaturesInput):
    """
    Explanation + Natural Language.
    Trả về cả JSON object và LLM-generated natural language.
    """
    X = pd.DataFrame([features.model_dump()])
    explanation = explanation_generator.generate(X, drift_status="unknown")

    # Generate natural language
    if llm_generator:
        natural_text = llm_generator.generate_explanation(explanation)
    else:
        natural_text = generate_template_explanation(explanation)

    return {
        "explanation_object": explanation,
        "natural_language": natural_text,
    }


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "model_loaded": predictor is not None}
