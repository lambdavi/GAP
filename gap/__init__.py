"""Shared GAP (Geometric Anchor Pre-training) components."""

from gap.loss import GAPLoss
from gap.encoder import build_gap_encoder
from gap.trainer import GAPPretrainConfig, GAPPretrainer

__all__ = ["GAPLoss", "build_gap_encoder", "GAPPretrainConfig", "GAPPretrainer"]
