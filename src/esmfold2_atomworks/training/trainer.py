"""Foundry ``FabricTrainer`` integration for ESMFold2.

*Gradients.* The release ``forward`` is ``@torch.inference_mode()``; tensors it
produces are inference tensors and can never carry autograd history. The
experimental ``forward`` can, but gates it on an **input**::

    torch.set_grad_enabled(res_type_soft is not None)  # experimental.py

So loading the experimental checkpoint is necessary and *not* sufficient: fed an
ordinary integer ``res_type``, it still runs with autograd off, and the loss
comes back with no ``grad_fn``. :meth:`ESMFold2Trainer.training_step` therefore
checks the real condition against the assembled inputs on every step, not just
the checkpoint flavour once at construction, and names which half is missing.

*Objective.* Pass a callable as ``loss=`` or override ``compute_loss``.
There is no default training objective.

*Labels.* The default pipeline carries model **inputs** only. For a structural
loss, ``build_esmfold2_pipeline(attach_labels=True)`` adds ``example["labels"]``:
the source coordinates on ESMFold2's atom axis, with a mask and no imputation
-- see ``docs/05_ROADMAP.md`` for how atoms are matched. Note that
``feats["gt_coords"]`` is not that: it is built from the prediction input and is
zeros at inference.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

# ``ESMFold2Trainer`` is supplied by the module-level ``__getattr__`` (PEP 562)
# at the bottom of this file, so that importing this module does not import
# Foundry -- whose ``__init__`` installs beartype/jaxtyping import hooks when
# TYPE_CHECK is set. It resolves normally for ``hydra`` ``_target_`` strings and
# for ``from ... import ESMFold2Trainer``; only static analysis cannot see it.
__all__ = ["ESMFold2Trainer", "GradientsUnavailableError"]  # noqa: F822


class GradientsUnavailableError(RuntimeError):
    """The loaded ESMFold2 cannot participate in autograd."""


def _one_example(batch: Any) -> dict:
    if isinstance(batch, (tuple, list)) and len(batch) == 1:
        batch = batch[0]
    if not isinstance(batch, dict):
        raise TypeError(
            "Expected one unbatched example (batch_size=1, collate_fn=list)"
        )
    return batch


def _fabric_trainer_base() -> Any:
    try:
        from foundry.trainers.fabric import FabricTrainer
    except ModuleNotFoundError as error:
        raise ImportError(
            "ESMFold2Trainer subclasses foundry.trainers.fabric.FabricTrainer, which "
            "rc-foundry < 1 provides; rc-foundry 1.0 removed the foundry package"
        ) from error
    return FabricTrainer


def make_trainer_class() -> Any:
    """Build the trainer class, importing Foundry lazily.

    Foundry's ``__init__`` installs beartype/jaxtyping import hooks when
    ``TYPE_CHECK`` is set, so importing it at module scope would impose that on
    anyone who only wants the adapter.
    """
    FabricTrainer = _fabric_trainer_base()

    class ESMFold2Trainer(FabricTrainer):
        """Trains ESMFold2 inside Foundry's Fabric loop.

        The two abstract methods of ``FabricTrainer`` are ``training_step`` and
        ``validation_step``; everything else -- optimizer and scheduler
        construction, checkpointing, DDP, EMA, logging -- is inherited.

        Note that ``training_step`` returns ``None``: Foundry's convention is to
        call ``self.fabric.backward(loss)`` inside the step and stash detached
        outputs on ``self._current_train_return`` for the callbacks to read.
        """

        def __init__(
            self,
            *,
            loss: Any = None,
            metrics: Any = None,
            seed: int | None = None,
            require_gradients: bool = True,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.loss_cfg = loss
            self.metrics_cfg = metrics
            self.seed = seed
            self.require_gradients = require_gradients

        # -- model -------------------------------------------------------

        def construct_model(self) -> None:
            """Instantiate the wrapper and register its native module.

            Foundry's base implementation instantiates ``train_cfg.model.net``
            and optionally wraps it in EMA; ``train_cfg.model.optimizer`` and
            ``.lr_scheduler`` sit beside it. ESMFold2's architecture comes from
            the checkpoint rather than from config, so ``model.net`` here is the
            wrapper's config (``AtomWorksESMFold2``), and ``wrapper.net`` -- the
            actual ``nn.Module`` -- is registered as the trainer's model, keeping
            optimizer and checkpoint handling pointed at real parameters.
            """
            import hydra

            wrapper = hydra.utils.instantiate(
                self.state["train_cfg"].model.net, _recursive_=False
            )
            if self.require_gradients and not wrapper.supports_soft_sequence_design:
                raise GradientsUnavailableError(
                    wrapper.explain_gradient_status({})
                    + " Pass require_gradients=False to run this trainer for "
                    "evaluation only."
                )

            # The language-model prior is not trained: the model computes it
            # without autograd and feeds the trunk a detached copy. Left
            # trainable, its parameters would sit in the optimizer, and in every
            # checkpoint's trainable set, for nothing.
            wrapper.net.train(self.require_gradients)
            if wrapper.esmc is not None:
                wrapper.esmc.requires_grad_(False).eval()

            self.wrapper = wrapper
            self.initialize_or_update_trainer_state({"model": wrapper.net})

        # -- steps -------------------------------------------------------

        def _assemble_network_inputs(self, example: dict) -> dict:
            """The feature dict, batched, on the fabric device.

            The pipeline emits unbatched CPU tensors (that is what
            ``prepare_esmfold2_input`` returns); the leading batch dimension is
            added here, exactly as ``ESMFold2InputBuilder.prepare_input`` does.
            """
            import torch

            feats = example["feats"]
            return {
                key: (
                    value[None].to(self.fabric.device)
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in feats.items()
            }

        def training_step(
            self, batch: Any, batch_idx: int, is_accumulating: bool
        ) -> None:
            import torch

            example = _one_example(batch)
            if not self.require_gradients:
                raise GradientsUnavailableError(
                    "require_gradients=False is evaluation only"
                )
            model = self.state["model"]
            wrapper = getattr(self, "wrapper", None)

            if wrapper is None:
                raise GradientsUnavailableError(
                    "construct_model() has not run, so the gradient contract "
                    "was never checked."
                )

            inputs = self._assemble_network_inputs(example)

            # Checked here, not only at construction: the experimental forward
            # gates autograd on an *input*, so a checkpoint that can produce
            # gradients still will not if the step does not supply a soft
            # sequence. Catching it there yields a loss with no grad_fn and a
            # flat curve; catching it here names the reason.
            if not wrapper.will_produce_gradients(inputs):
                raise GradientsUnavailableError(wrapper.explain_gradient_status(inputs))

            # Foundry switches the entire network back to train after validation.
            if wrapper.esmc is not None:
                wrapper.esmc.eval()
            sync = (
                self.fabric.no_backward_sync(model)
                if is_accumulating
                else nullcontext()
            )
            with sync:
                output = model(**inputs)
                loss = self.compute_loss(output, example)
                if (
                    not isinstance(loss, torch.Tensor)
                    or not loss.is_floating_point()
                    or loss.ndim
                    or not loss.isfinite()
                ):
                    raise ValueError("Expected a finite scalar loss tensor")
                if not loss.requires_grad or loss.grad_fn is None:
                    raise GradientsUnavailableError("Loss has no gradient path")
                # Existing .grad values can belong to an earlier microbatch.
                params = tuple(p for p in model.parameters() if p.requires_grad)
                if not params:
                    raise GradientsUnavailableError("Model has no trainable parameters")
                reached = []
                with torch.autograd.graph.register_multi_grad_hook(
                    params, lambda _: reached.append(True), mode="any"
                ):
                    self.fabric.backward(loss / self.grad_accum_steps)
                if not reached:
                    raise GradientsUnavailableError(
                        "Loss did not reach any model parameter"
                    )

            self._current_train_return = {
                "loss": loss.detach(),
                "example_id": example.get("example_id"),
            }

        def validation_step(
            self, batch: Any, batch_idx: int, val_loader_name: str | None = None
        ) -> dict:
            import torch

            example = _one_example(batch)
            model = self.state["model"]
            with torch.inference_mode():
                output = model(**self._assemble_network_inputs(example))
                return {
                    "example_id": example.get("example_id"),
                    **self.compute_metrics(output, example),
                }

        # -- supplied by the caller --------------------------------------

        def compute_loss(self, output: dict, example: dict) -> Any:
            """Evaluate the caller's objective on one example."""
            if self.loss_cfg is None:
                raise NotImplementedError(
                    "Supply a loss via loss= or override compute_loss"
                )
            return self.loss_cfg(output, example)

        def compute_metrics(self, output: dict, example: dict) -> dict:
            return {} if self.metrics_cfg is None else self.metrics_cfg(output, example)

    return ESMFold2Trainer


def __getattr__(name: str) -> Any:
    if name == "ESMFold2Trainer":
        trainer = make_trainer_class()
        trainer.__qualname__ = name
        globals()[name] = trainer
        return trainer
    raise AttributeError(name)
