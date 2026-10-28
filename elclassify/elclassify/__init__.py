"""Elclassify - standalone, pluggable IFC element classifier.

Pick any of the 15 ranked models, point it at an IFC file, get a predicted
class (+confidence) per element. Built to be plugged into other BIM
tooling: the only inputs are a model name and a file path, and the only
soft dependency is the sibling buvisdata-backend directory this ships
alongside (see elclassify.backend_link).

    from elclassify import BuvisClassifier, list_models

    for spec in list_models():
        print(spec.name, spec.test_accuracy)

    clf = BuvisClassifier("MeshFaceNet")
    predictions = clf.predict_ifc("model.ifc")
    summary = clf.predict_class_summary("model.ifc", target_class="Wall")
"""
from elclassify.predictor import BuvisClassifier, ClassSummary, ElementPrediction
from elclassify.registry import ModelSpec, get_model_spec, list_models

__all__ = [
    "BuvisClassifier", "ClassSummary", "ElementPrediction",
    "ModelSpec", "get_model_spec", "list_models",
]
