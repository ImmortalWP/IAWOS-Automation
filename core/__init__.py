# Lazy imports so individual core submodules can load independently
# when optional dependencies (e.g. numpy, sentence-transformers) are missing.
_EXPORTS = {
    "ASRModule": "core.asr",
    "NLPProcessor": "core.nlp",
    "IntentClassifier": "core.classifier",
    "WorkflowOrchestrator": "core.orchestrator",
    "AutomationEngine": "core.automation",
}


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module = importlib.import_module(module_name)
    return getattr(module, name)


__all__ = list(_EXPORTS)
