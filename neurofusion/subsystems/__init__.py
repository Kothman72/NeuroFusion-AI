"""Registry of every subsystem integrated into NeuroFusion AI."""

# Unpickling a saved model imports scikit-learn / XGBoost submodules lazily. When several Streamlit
# sessions do that at once, circular imports can deadlock, so import the stack once, in a fixed order.
import sklearn.compose  # noqa: F401
import sklearn.ensemble  # noqa: F401
import sklearn.impute  # noqa: F401
import sklearn.linear_model  # noqa: F401
import sklearn.model_selection  # noqa: F401
import sklearn.pipeline  # noqa: F401
import sklearn.preprocessing  # noqa: F401
import xgboost  # noqa: F401

from neurofusion.subsystems import alzheimer, brain_tumor, epilepsy, stroke_clinical, stroke_ct

# Order = order of presentation in the app.
MODULES = {
    module.INFO.key: module
    for module in (epilepsy, stroke_clinical, alzheimer, brain_tumor, stroke_ct)
}

TABULAR_KEYS = ("epilepsy", "stroke_clinical")
IMAGE_KEYS = ("alzheimer", "brain_tumor", "stroke_ct")


def all_info():
    return [module.INFO for module in MODULES.values()]
