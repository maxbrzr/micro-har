"""Baselines and the training loop, on synthetic data (no dataset download)."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from micro_har import count_parameters  # noqa: E402
from micro_har.cost import cnn_har, liteway, liteway_light, micro_har, nano_har, tinierhar  # noqa: E402
from micro_har.registry import MODELS, build_model, canonical_model, parse_model_spec  # noqa: E402
from micro_har.train import TrainConfig, evaluate, parse_splits, run_experiment, train_fold  # noqa: E402

COSTS = {"cnn-har": cnn_har, "liteway-light": liteway_light, "nano-har": nano_har, "micro-har": micro_har,
         "liteway": liteway, "tinierhar": tinierhar}


@pytest.mark.parametrize("name", sorted(COSTS))  # every network; the random forest has its own tests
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


def test_incomplete_batches_are_skipped_and_curves_recorded():
    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(6, 2)
            self.train_sizes = []

        def forward(self, x):
            if self.training:
                self.train_sizes.append(len(x))
            return self.linear(x.flatten(1))

    y = torch.randint(0, 2, (33,))
    ds = TensorDataset(y, torch.randn(33, 2, 3))
    loaders = {k: DataLoader(ds, batch_size=16) for k in ("train", "val")}
    cfg = TrainConfig(epochs=3, batch_size=16, patience=3)
    model = Recorder()
    _, epochs_run, history = train_fold(model, loaders, cfg, 2, {0: 1.0, 1: 1.0}, torch.device("cpu"))
    assert model.train_sizes == [16] * 6
    assert epochs_run == 3 and [h["epoch"] for h in history] == [1, 2, 3]
    assert set(history[0]) == {"epoch", "lr", "train_loss", "val_loss", "val_f1", "val_accuracy"}


def test_validation_loss_drives_lr_decay_and_stopping(monkeypatch):
    losses = iter([1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])

    def scripted(*args, **kwargs):
        return {"loss": next(losses), "f1": 0.5, "accuracy": 0.5}

    monkeypatch.setattr("micro_har.train.evaluate", scripted)
    model = torch.nn.Linear(6, 2)
    ds = TensorDataset(torch.zeros(16, dtype=torch.long), torch.zeros(16, 6))
    loaders = {k: DataLoader(ds, batch_size=16) for k in ("train", "val")}
    cfg = TrainConfig(epochs=50, batch_size=16, patience=4, lr_patience=2, lr=1e-3, class_weights=False)
    best_epoch, epochs_run, history = train_fold(model, loaders, cfg, 2, {}, torch.device("cpu"))
    assert best_epoch == 1 and epochs_run == 6
    assert [h["lr"] for h in history] == pytest.approx([1e-3] * 4 + [5e-4] * 2)


def test_resume_refuses_a_run_from_a_different_architecture(tmp_path):
    cfg = TrainConfig(window_time=1, epochs=1, batch_size=16)
    data = FakeData()
    device = torch.device("cpu")
    run_dir = run_experiment(cfg, data, tmp_path, device, splits="0")
    path = run_dir / "result.json"
    result = json.loads(path.read_text())
    result["splits"][0]["params"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(SystemExit, match="parameters"):
        run_experiment(cfg, data, tmp_path, device)


def test_run_log_records_epochs_appends_on_resume_and_keeps_failures(tmp_path):
    cfg = TrainConfig(window_time=1, epochs=2, batch_size=16, patience=2)
    data = FakeData()
    device = torch.device("cpu")
    run_dir = run_experiment(cfg, data, tmp_path, device, splits="0")
    text = (run_dir / "train.log").read_text()
    assert "fold 0: epoch 2 lr" in text and "val_loss" in text and "fold 0: test F1" in text
    assert text.count(" start device=") == 1 and "pooled test macro-F1" in text

    run_experiment(cfg, data, tmp_path, device, splits="0")
    text = (run_dir / "train.log").read_text()
    assert text.count(" start device=") == 2 and "already complete" in text

    class Broken(FakeData):
        def fold(self, split, batch_size):
            raise RuntimeError("data went missing")

    with pytest.raises(RuntimeError):
        run_experiment(TrainConfig(seed=7, window_time=1, epochs=1), Broken(), tmp_path, device)
    failed = next(p for p in tmp_path.iterdir() if "seed7" in p.name)
    assert "data went missing" in (failed / "train.log").read_text()


def test_model_spec_parsing():
    assert parse_model_spec("nano-har+width=8,residual=false") == ("nano-har", {"width": 8, "residual": False})
    assert canonical_model("nano-har+n_mix=2,width=8") == canonical_model("nano-har+width=8,n_mix=2")
    assert canonical_model("nano-har+n_mix=3,multi_scale=true") == "nano-har"
    assert canonical_model("nano-har+n_mix=1,multi_scale=false") == "nano-har+multi_scale=false,n_mix=1"
    assert canonical_model("nano-har+dropout=0.3") == "nano-har"
    assert canonical_model("nano-har+dropout=0") == "nano-har+dropout=0.0"
    for bad in ("nano-har+nope=1", "nano-har+residual=1", "cnn-har+n_mix=2", "foo", "nano-har+width=0"):
        with pytest.raises(ValueError):
            parse_model_spec(bad)


def test_variant_gets_its_own_run_and_pooled_score(tmp_path):
    spec = "nano-har+n_mix=2,residual=false"
    cfg = TrainConfig(model=spec, window_time=1, epochs=2, batch_size=16)
    run_dir = run_experiment(cfg, FakeData(), tmp_path, torch.device("cpu"), splits="0")
    assert run_dir.name.startswith(spec)
    result = json.loads((run_dir / "result.json").read_text())
    assert result["test_f1_pooled"] is not None and len(result["test_per_class_f1_pooled"]) == 2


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
    assert len(result["splits"][0]["history"]) == result["splits"][0]["epochs_run"]
    assert len(by_subject) == 4 and sum(sum(map(sum, cm)) for cm in by_subject.values()) == 64

    run_experiment(cfg, data, tmp_path, device)  # fold 0 is skipped, fold 1 runs
    assert data.calls == 3  # fold 1, plus the resume check
    assert json.loads((run_dir / "result.json").read_text())["completed"] == 2

    with pytest.raises(SystemExit):
        run_experiment(TrainConfig(model=name, window_time=1, epochs=1), data, tmp_path, device)
