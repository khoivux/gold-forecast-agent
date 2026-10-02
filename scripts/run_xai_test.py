"""
Script test end-to-end luồng XAI / Concept.
Luồng: Load model → SHAP → Concept Mapping → Context Engine → Evidence → Explanation Object

Chạy: python scripts/run_xai_test.py
Yêu cầu: Đã chạy run_pipeline_test.py trước (cần saved model + sample data)
"""

import sys
import json
from pathlib import Path

# Thêm project root vào sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from models.data_utils import load_dataset, create_target_variable, get_feature_columns
from models.predict import GoldPredictor
from xai.shap_explainer import SHAPExplainer
from xai.context_engine import ContextEngine
from xai.concept_mapper import validate_mapping, get_concept_names
from xai.evidence import generate_evidence_for_context
from xai.explanation import ExplanationGenerator, NumpyEncoder
from xai.llm_explanation import generate_template_explanation


def main():
    # ========== STEP 0: Load data + model ==========
    print("=" * 70)
    print("STEP 0: Load data & trained model")
    print("=" * 70)

    data_path = project_root / "data" / "sample_gold_data.csv"
    model_path = project_root / "saved_models" / "xgboost_best.joblib"

    if not data_path.exists() or not model_path.exists():
        print("Chua co data hoac model. Chay run_pipeline_test.py truoc!")
        sys.exit(1)

    df = load_dataset(str(data_path))
    df = create_target_variable(df)
    feature_cols = get_feature_columns(df)

    predictor = GoldPredictor(str(model_path))
    print(f"  Model loaded: {predictor.model_name}")
    print(f"  Features: {len(feature_cols)}")

    # ========== STEP 1: Validate Concept Mapping ==========
    print("\n" + "=" * 70)
    print("STEP 1: Validate Concept Mapping vs Dataset")
    print("=" * 70)

    validation = validate_mapping(feature_cols)
    print(f"  Concepts: {get_concept_names()}")
    print(f"  Mapped & Available: {len(validation['mapped_and_available'])} features")
    print(f"    {validation['mapped_and_available']}")
    print(f"  Mapped but MISSING: {len(validation['mapped_but_missing'])} features")
    if validation['mapped_but_missing']:
        print(f"    {validation['mapped_but_missing']}")
    print(f"  Available but Unmapped: {len(validation['available_but_unmapped'])} features")
    if validation['available_but_unmapped']:
        print(f"    {validation['available_but_unmapped']}")

    # ========== STEP 2: SHAP Explainer ==========
    print("\n" + "=" * 70)
    print("STEP 2: SHAP TreeExplainer")
    print("=" * 70)

    explainer = SHAPExplainer(predictor.model)
    sample = df[feature_cols].iloc[[-1]]  # last row

    shap_result = explainer.explain(sample)
    shap_values = shap_result["shap_values"]
    feature_values = shap_result["feature_values"]

    print(f"  Base value: {shap_result['base_value']:.6f}")
    print(f"  Top 5 SHAP features:")
    sorted_shap = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    for name, val in sorted_shap[:5]:
        print(f"    {name}: {val:+.6f}")

    # ========== STEP 3: Context Engine ==========
    print("\n" + "=" * 70)
    print("STEP 3: Context Engine - Compute Context Scores")
    print("=" * 70)

    engine = ContextEngine()
    contexts = engine.compute_contexts(shap_values, feature_values)

    for ctx in contexts:
        print(f"\n  [{ctx['strength'].upper():>8}] {ctx['name']}")
        print(f"           Score: {ctx['score']:+.6f} (normalized: {ctx['normalized_score']:.3f})")
        print(f"           {ctx['description']}")
        for feat in ctx['contributing_features']:
            print(f"             - {feat['name']}: value={feat['value']:.4f}, shap={feat['shap']:+.6f}")

    # ========== STEP 4: Evidence Generation ==========
    print("\n" + "=" * 70)
    print("STEP 4: Evidence Generation")
    print("=" * 70)

    for ctx in contexts:
        evidences = generate_evidence_for_context(ctx['contributing_features'])
        ctx['evidence'] = evidences
        print(f"\n  {ctx['name']}:")
        for ev in evidences:
            print(f"    -> {ev}")

    # ========== STEP 5: Uncertainty Estimation ==========
    print("\n" + "=" * 70)
    print("STEP 5: Uncertainty Estimation")
    print("=" * 70)

    uncertainty = engine.estimate_uncertainty(predictor.model, sample)
    print(f"  Uncertainty: {uncertainty}")

    # ========== STEP 6: Full Explanation Object ==========
    print("\n" + "=" * 70)
    print("STEP 6: Full Explanation Object (ExplanationGenerator)")
    print("=" * 70)

    gen = ExplanationGenerator(predictor, explainer, engine)
    explanation_obj = gen.generate(sample)

    # Save JSON to file
    output_path = project_root / "data" / "sample_explanation.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(explanation_obj, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    print(f"  Explanation Object saved to: {output_path}")
    print(f"  Keys: {list(explanation_obj.keys())}")
    print(f"  Contexts: {len(explanation_obj['contexts'])}")
    print(f"  Prediction: {explanation_obj['prediction']}")

    # ========== STEP 7: Template Explanation (no LLM) ==========
    print("\n" + "=" * 70)
    print("STEP 7: Template Explanation (fallback, no LLM API needed)")
    print("=" * 70)

    template_text = generate_template_explanation(explanation_obj)
    print()
    print(template_text)

    # ========== DONE ==========
    print("\n" + "=" * 70)
    print("XAI PIPELINE TEST COMPLETE - ALL STEPS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
