"""Baselines and the training loop, on synthetic data (no dataset download)."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from nano_har import count_parameters  # noqa: E402
from nano_har.cost import cnn_har, liteway_light, nano_har  # noqa: E402
from nano_har.registry import MODELS, build_model  # noqa: E402
from nano_har.train import TrainConfig, evaluate, parse_splits, run_experiment  # noqa: E402

COSTS = {"cnn-har": cnn_har, "liteway-light": liteway_light, "nano-har": nano_har}


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("T", [50, 100, 150])
def test_models_match_shape_and_cost_model(name, T):
    model = build_model(name, T, 6, 12).eval()
    assert model(torch.randn(2, T, 6)).shape == (2, 12)
    assert count_parameters(model) == COSTS[name](T, 6, 12).params


def test_parse_splits():
    assert parse_splits(None, 3) == [0, 1, 2]
    assert parse_splits("0,2-3", 5) == [0, 2, 3]
    with pytest.raises(ValueError):
        parse_splits("5", 5)


def test_macro_f1_is_correct():
    class Fixed(torch.nn.Module):
        def forward(self, x):
            return x

    # Class 0: 1 TP, 1 FN -> 2/3. Class 1: 1 TP, 1 FP -> 2/3. Class 2 absent -> left out.
    logits = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0]])
    loader = [(torch.tensor([0, 0, 1]), logits)]
    result = evaluate(Fixed(), loader, 3, torch.device("cpu"))
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(2 / 3)


class FakeData:
    """Separable two-class windows: the class sets the sign of the signal."""

    n_classes = 2
    splits = [SimpleNamespace(), SimpleNamespace()]

    def __init__(self):
        self.calls = 0

    def test_subjects(self, split):
        return [i % 4 for i in range(64)]

    def fold(self, split, batch_size):
        self.calls += 1
        y = torch.randint(0, 2, (64,))
        x = (2.0 * y - 1).reshape(-1, 1, 1) + 0.1 * torch.randn(64, 50, 3)
        ds = TensorDataset(y, x)
        return {k: DataLoader(ds, batch_size=batch_size) for k in ("train", "val", "test")}, {0: 1.0, 1: 1.0}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_run_learns_writes_results_and_resumes(tmp_path, name):
    cfg = TrainConfig(model=name, window_time=1, epochs=15, batch_size=16, patience=15)
    data = FakeData()
    device = torch.device("cpu")
    run_dir = run_experiment(cfg, data, tmp_path, device, splits="0")
    result = json.loads((run_dir / "result.json").read_text())
    assert result["completed"] == 1 and result["n_splits"] == 2
    assert result["test_f1_mean"] > 0.9
    assert (run_dir / "model_split_0.pt").exists()
    by_subject = result["splits"][0]["test_confusion_by_subject"]
    assert len(by_subject) == 4 and sum(sum(map(sum, cm)) for cm in by_subject.values()) == 64

    run_experiment(cfg, data, tmp_path, device)  # fold 0 is skipped, fold 1 runs
    assert data.calls == 2
    assert json.loads((run_dir / "result.json").read_text())["completed"] == 2

    with pytest.raises(SystemExit):
        run_experiment(TrainConfig(model=name, window_time=1, epochs=1), data, tmp_path, device)
