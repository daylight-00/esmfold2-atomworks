"""``ESMFold2Trainer`` against Foundry's trainer, with the model replaced.

What is checked: the config layout the trainer reads (``model.net``,
``model.optimizer``), that the native module is what the optimizer is given, and
that the gradient preconditions refuse with their reasons. The model is a stand-in
that holds the same interface as ``AtomWorksESMFold2``; no weights, no GPU.
"""

from __future__ import annotations

import pytest

pytest.importorskip("foundry")
torch = pytest.importorskip("torch")
omegaconf = pytest.importorskip("omegaconf")


class FakeNet(torch.nn.Linear):
    def forward(self, *, res_type_soft):
        return super().forward(res_type_soft)


class FakeWrapper:
    """The part of ``AtomWorksESMFold2`` the trainer uses."""

    def __init__(self, soft_sequence: bool = True) -> None:
        self.net = FakeNet(3, 1).eval()
        self.esmc = torch.nn.Linear(3, 3)
        self.soft_sequence = soft_sequence

    @property
    def supports_soft_sequence_design(self) -> bool:
        return self.soft_sequence

    def will_produce_gradients(self, inputs: dict) -> bool:
        return self.soft_sequence and "res_type_soft" in inputs

    def explain_gradient_status(self, inputs: dict) -> str:
        return "no soft sequence" if self.soft_sequence else "no experimental model"


def _trainer(**kwargs):
    from esmfold2_atomworks.training.trainer import make_trainer_class

    class Trainer(make_trainer_class()):
        def compute_loss(self, output, example):
            return output.sum()

    trainer = Trainer(
        accelerator="cpu", devices_per_node=1, strategy="auto", precision="32-true"
    )
    trainer.__dict__.update(kwargs)
    return trainer


def _config(**wrapper):
    return omegaconf.OmegaConf.create(
        {
            "model": {
                "net": {"_target_": "test_trainer_contract.FakeWrapper", **wrapper},
                "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-3},
                "lr_scheduler": None,
                "ema": None,
            }
        }
    )


def _built(**wrapper):
    trainer = _trainer()
    trainer.initialize_or_update_trainer_state({"train_cfg": _config(**wrapper)})
    trainer.construct_model()
    return trainer


def test_the_wrapper_comes_from_model_net_and_its_module_is_registered():
    trainer = _built()
    trainer.construct_optimizer()

    assert trainer.state["model"] is trainer.wrapper.net
    (group,) = trainer.state["optimizer"].param_groups
    assert {id(p) for p in group["params"]} == {
        id(p) for p in trainer.wrapper.net.parameters()
    }


def test_the_language_model_backbone_is_frozen():
    trainer = _built()
    assert not any(p.requires_grad for p in trainer.wrapper.esmc.parameters())
    assert all(p.requires_grad for p in trainer.wrapper.net.parameters())


def test_a_model_that_cannot_produce_gradients_is_refused_at_construction():
    from esmfold2_atomworks.training.trainer import GradientsUnavailableError

    trainer = _trainer()
    trainer.initialize_or_update_trainer_state(
        {"train_cfg": _config(soft_sequence=False)}
    )
    with pytest.raises(GradientsUnavailableError, match="no experimental model"):
        trainer.construct_model()


def test_a_step_without_a_soft_sequence_is_refused_with_the_reason():
    from esmfold2_atomworks.training.trainer import GradientsUnavailableError

    trainer = _built()
    example = {"feats": {"res_type": torch.zeros(4, dtype=torch.long)}}
    with pytest.raises(GradientsUnavailableError, match="no soft sequence"):
        trainer.training_step([example], 0, False)


def test_a_step_without_construct_model_is_refused():
    from esmfold2_atomworks.training.trainer import GradientsUnavailableError

    trainer = _trainer()
    trainer.initialize_or_update_trainer_state({"model": torch.nn.Linear(1, 1)})
    with pytest.raises(GradientsUnavailableError, match="never checked"):
        trainer.training_step([{"feats": {}}], 0, False)


def test_a_step_runs_the_model_the_loss_and_the_backward():
    trainer = _built()
    net = trainer.wrapper.net
    # The stand-in "model" takes the batched features as keywords.
    net.forward = lambda **inputs: net.weight.sum() * inputs["res_type_soft"].sum()
    example = {"feats": {"res_type_soft": torch.ones(2, 3)}, "example_id": "e"}

    trainer.training_step([example], 0, False)

    assert net.weight.grad is not None and net.weight.grad.abs().sum() > 0
    assert trainer._current_train_return["example_id"] == "e"
    assert torch.isfinite(trainer._current_train_return["loss"])


def test_an_objective_must_be_supplied():
    from esmfold2_atomworks.training.trainer import make_trainer_class

    trainer = make_trainer_class()(accelerator="cpu", devices_per_node=1)
    with pytest.raises(NotImplementedError, match="Supply a loss"):
        trainer.compute_loss({}, {})


@pytest.mark.parametrize("batch", [[], [{}, {}], ("wrong",)])
def test_requires_one_example(batch):
    trainer = _built()
    with pytest.raises(TypeError, match="batch_size=1"):
        trainer.training_step(batch, 0, False)
    with pytest.raises(TypeError, match="batch_size=1"):
        trainer.validation_step(batch, 0)


def _example():
    return {"feats": {"res_type_soft": torch.ones(2, 3)}, "example_id": "test"}


def _fabric_trainer(loss, **kwargs):
    from esmfold2_atomworks.training.trainer import ESMFold2Trainer

    trainer = ESMFold2Trainer(
        loss=loss,
        accelerator="cpu",
        devices_per_node=1,
        strategy="auto",
        precision="32-true",
        grad_accum_steps=2,
        n_examples_per_epoch=2,
        **kwargs,
    )
    trainer.fabric.launch()
    cfg = _config()
    cfg.model.lr_scheduler = {
        "_target_": "torch.optim.lr_scheduler.StepLR",
        "step_size": 1,
    }
    trainer.initialize_or_update_trainer_state({"train_cfg": cfg})
    trainer.construct_model()
    trainer.construct_optimizer()
    trainer.construct_scheduler()
    return trainer


def test_accumulation_scales_each_backward_and_rejects_stale_gradients():
    from esmfold2_atomworks.training.trainer import GradientsUnavailableError

    trainer = _fabric_trainer(lambda output, example: output.sum())
    trainer.setup_model_optimizers_and_schedulers()
    trainer.training_step(_example(), 0, True)
    net = trainer.wrapper.net
    torch.testing.assert_close(net.weight.grad, torch.ones_like(net.weight))
    for loss in [torch.tensor(float("nan")), torch.ones(2), torch.tensor(1)]:
        trainer.loss_cfg = lambda output, example, loss=loss: loss
        with pytest.raises(ValueError, match="finite scalar"):
            trainer.training_step(_example(), 1, False)
    trainer.loss_cfg = lambda output, example: output.sum().detach()
    with pytest.raises(GradientsUnavailableError, match="no gradient path"):
        trainer.training_step(_example(), 1, False)
    trainer.loss_cfg = lambda output, example: torch.tensor(1.0, requires_grad=True) * 2
    with pytest.raises(GradientsUnavailableError, match="did not reach"):
        trainer.training_step(_example(), 1, False)


def test_foundry_fit_validation_and_resume(tmp_path):
    from foundry.utils.weights import CheckpointConfig

    calls = []

    def probe(output, example):
        calls.append((trainer.wrapper.net.training, output.requires_grad))
        assert not trainer.wrapper.esmc.training
        return output.sum()

    def metrics(output, example):
        probe(output, example)
        return {"mean": output.mean()}

    loader = torch.utils.data.DataLoader([_example(), _example()], collate_fn=list)
    trainer = _fabric_trainer(probe, metrics=metrics, max_epochs=1, output_dir=tmp_path)
    initial = trainer.wrapper.net.weight.detach().clone()
    trainer.fit(loader, {"check": loader})
    assert calls == [(True, True)] * 2 + [(False, False)] * 2
    assert trainer.state["global_step"] == 1
    assert not torch.equal(initial, trainer.wrapper.net.weight)
    restored = _fabric_trainer(probe)
    restored.setup_model_optimizers_and_schedulers()
    restored.load_checkpoint(tmp_path / "ckpt" / "epoch-0000.ckpt")
    assert restored.state["global_step"] == 1
    assert (
        restored.state["scheduler_cfg"].state_dict()
        == trainer.state["scheduler_cfg"].state_dict()
    )
    for key in ("model", "optimizer"):
        torch.testing.assert_close(
            restored.state[key].state_dict(),
            trainer.state[key].state_dict(),
            rtol=0,
            atol=0,
        )

    trainer = _fabric_trainer(probe, max_epochs=2)
    trainer.fit(loader, ckpt_config=CheckpointConfig(path=tmp_path / "ckpt"))
    assert trainer.state["current_epoch"] == trainer.state["global_step"] == 2
    assert trainer.state["scheduler_cfg"].scheduler.last_epoch == 2
