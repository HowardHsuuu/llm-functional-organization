"""FuncOrg — experiments on functional organization in causal language models."""

from . import materials
from .catalog import catalog, catalog_records, prepare_network
from .corpus import PreparedCorpus, prepare_corpus
from .datasets import download_corpora, modularity_tasks
from .localization import Contrast
from .modularity import load_modularity, load_modularity_tasks, modularity_records
from .networks import Network
from .pairs import PromptPair
from .presets import Choice, NetworkSpec, preset, presets
from .selection import NoEligibleSize
from .study import Study, localize, localize_pairs

__all__ = [
    "Choice",
    "Contrast",
    "Network",
    "NetworkSpec",
    "NoEligibleSize",
    "PreparedCorpus",
    "PromptPair",
    "Study",
    "catalog",
    "catalog_records",
    "download_corpora",
    "load_modularity",
    "load_modularity_tasks",
    "localize",
    "localize_pairs",
    "materials",
    "modularity_records",
    "modularity_tasks",
    "prepare_corpus",
    "prepare_network",
    "preset",
    "presets",
]
__version__ = "0.5.0b5"
