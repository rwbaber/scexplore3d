"""scexplore3d: explore 3D single-cell embeddings in Jupyter or in the browser."""

__version__ = "0.1.0"

from ._core import (
    apply_view,
    basis_from_direction,
    check_view,
    find_embeddings,
    load_view,
    make_view,
    project,
    save_view,
)
from ._embed import available_methods, embed_3d
from ._html import write_html
from ._payload import build_payload
from ._score import best_view, label_scores, score_view, score_views
from ._serve import serve
from ._summary import summary
from ._widget import ViewWidget, show

__all__ = [
    "apply_view",
    "available_methods",
    "basis_from_direction",
    "best_view",
    "build_payload",
    "check_view",
    "embed_3d",
    "find_embeddings",
    "label_scores",
    "load_view",
    "make_view",
    "project",
    "save_view",
    "score_view",
    "score_views",
    "serve",
    "summary",
    "show",
    "ViewWidget",
    "write_html",
]
