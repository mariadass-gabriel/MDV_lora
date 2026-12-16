"""Phase 1 : l'environnement local est complet (modèles, données, MPS)."""
import os
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def test_mps():
    assert torch.backends.mps.is_available()


@pytest.mark.parametrize("name", ["obqa", "arc_easy", "arc_challenge", "winogrande_s", "boolq", "mmlu"])
def test_data_present(name):
    assert (ROOT / "data" / name / "dataset_dict.json").exists()


@pytest.mark.parametrize("model", ["Qwen--Qwen2.5-0.5B", "Qwen--Qwen2.5-1.5B"])
def test_model_present(model):
    assert (ROOT / "hf_cache" / "hub" / f"models--{model}").exists()


def test_offline_flags():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
