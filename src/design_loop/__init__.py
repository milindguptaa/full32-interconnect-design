"""
design_loop - forward design-synthesis loop for interposer layouts.

Given UCIe specs, propose a layout -> predict its S-parameters with a surrogate
-> convert to UCIe VTF loss/crosstalk (5.7.1) -> check the Table 5-11 mask ->
iterate until a compact, mask-passing ("valid") layout is found.

Runs today on an OpenInterconnect proxy surrogate or Dan's local CPW surrogate
behind the same `SurrogateSimulator` interface.

Private datasets and model releases are not part of this public source tree.
The optional surrogate adapters require explicitly configured external inputs.
"""

from .layout import Layout, LayoutSpace, PairGeometry
from .loop import DesignLoop, LoopResult
from .proposer import DesignProposer, GeneticProposer, RandomProposer
from .specs import Evaluation, SpecSet
from .surrogate import DanSurrogate, ProxySurrogate, SurrogateSimulator
from .ucie import UCIeLimits
from .full32 import Full32Design, Full32Space, TargetSpec
from . import vtf

__all__ = [
    "Layout",
    "LayoutSpace",
    "PairGeometry",
    "DesignLoop",
    "LoopResult",
    "DesignProposer",
    "RandomProposer",
    "GeneticProposer",
    "Evaluation",
    "SpecSet",
    "SurrogateSimulator",
    "ProxySurrogate",
    "DanSurrogate",
    "UCIeLimits",
    "Full32Design",
    "Full32Space",
    "TargetSpec",
    "vtf",
]
