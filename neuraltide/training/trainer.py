import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Literal

import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.network import NetworkOutput, NetworkRNN
from neuraltide.core.types import StateList, TensorType
from neuraltide.training.losses import CompositeLoss

try:
    from neuraltide.training.adjoint import AdjointSolver
except ImportError:
    AdjointSolver = None


@dataclass
class TrainingHistory:
    """История обучения."""

    loss_history: list[float]
    epochs: int

    def to_dict(self) -> dict:
        return {
            "loss_history": self.loss_history,
            "epochs": self.epochs,
        }


class Trainer:
    """
    Высокоуровневый API обучения.

    Args:
        network: сеть.
        loss_fn: функция потерь.
        optimizer: оптимизатор.
        grad_method: метод вычисления градиентов: "bptt" (по умолчанию) или "adjoint".
        grad_clip_norm: максимальная норма градиента (0.0 — без клиппинга).
        run_eagerly: отключить tf.function для отладки.
        jit_compile: компилировать train step через XLA
            (tf.function(jit_compile=True) вокруг _compute_and_apply_grads).
            Несовместим с run_eagerly=True (ValueError) и пока не поддержан
            при grad_method='adjoint' (NotImplementedError: дискретный
            adjoint внутри скомпилированного tf.function не проверен).
            Градиент под XLA не компилируется для интеграторов
            AdaptiveRK/ExponentialEuler — ошибка при первом train_step
            (см. ограничения NetworkRNN.jit_compile). Прогон сети внутри
            jit train step идёт через её изолированный tf.function-инстанс
            скана (network(..., _xla_scan=True)), чтобы градиентные кэши
            не делились с прежними non-jit прогонами той же сети
            (TF 2.21: InvalidArgumentError «BroadcastGradientArgs must be
            a compile-time constant» в while_grad, см.
            tests/crashers/repro_xla_interference.py).
        chunk_length: None (default) — целый прогон одним сканом; иначе
            чанкованный прогон сегментами длины chunk_length с памятью
            градиента O(chunk_length) (см. NetworkRNN.call). Несовместим
            с grad_method='adjoint' (ValueError: adjoint хранит O(T)
            стекированных состояний; O(1) по T — только локальные графы шага).
        chunk_grad: 'checkpointed' (default, точный BPTT с пересчётом
            сегментов) | 'truncated' (дёшево, градиент смещён).
    """

    def __init__(
        self,
        network: NetworkRNN,
        loss_fn: CompositeLoss,
        optimizer: tf.keras.optimizers.Optimizer,
        grad_method: Literal["bptt", "adjoint"] = "bptt",
        grad_clip_norm: float = 0.0,
        run_eagerly: bool = False,
        jit_compile: bool = False,
        chunk_length: int | None = None,
        chunk_grad: str = "checkpointed",
    ):
        if run_eagerly and jit_compile:
            raise ValueError(
                "run_eagerly=True и jit_compile=True несовместимы: "
                "eager-режим отключает компиляцию train step."
            )
        if jit_compile and grad_method == "adjoint":
            raise NotImplementedError(
                "jit_compile=True с grad_method='adjoint' пока не поддержан: "
                "дискретный adjoint внутри скомпилированного tf.function "
                "не проверен. Используйте jit_compile=False "
                "или grad_method='bptt'."
            )
        if grad_method == "adjoint" and chunk_length is not None:
            raise ValueError(
                "chunk_length с grad_method='adjoint' не поддержан: "
                "adjoint хранит O(T) состояний, а смешение с чанкингом "
                "не реализовано. Используйте grad_method='bptt' "
                "или chunk_length=None."
            )
        if chunk_length is not None and chunk_grad not in (
            "checkpointed",
            "truncated",
        ):
            raise ValueError(
                f"Unknown chunk_grad '{chunk_grad}'; expected "
                "'checkpointed' or 'truncated'."
            )
        self.network = network
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.grad_method = grad_method
        self.grad_clip_norm = grad_clip_norm
        self.run_eagerly = run_eagerly
        self.jit_compile = jit_compile
        self.chunk_length = chunk_length
        self.chunk_grad = chunk_grad
        self._adjoint_solver = None

        if grad_method == "adjoint" and AdjointSolver is None:
            raise ImportError("adjoint method not available")

        self._compiled_train_step: tf.types.experimental.ConcreteFunction | None = None
        if grad_method != "adjoint" and not run_eagerly:
            self._compiled_train_step = tf.function(
                self._compute_and_apply_grads, jit_compile=jit_compile
            )

    @staticmethod
    def _extract_targets(loss_fn) -> dict[str, TensorType]:
        """Collect target tensors from a (possibly composite) loss."""
        targets: dict[str, TensorType] = {}
        terms = (
            loss_fn.terms if isinstance(loss_fn, CompositeLoss) else [(1.0, loss_fn)]
        )
        for _, sub in terms:
            tgt = getattr(sub, "target", None)
            if isinstance(tgt, dict):
                targets.update(tgt)
        return targets

    def _get_adjoint_solver(self):
        if self._adjoint_solver is None:
            self._adjoint_solver = AdjointSolver(self.network)
        return self._adjoint_solver

    def _apply_constraints(self):
        for v in self.network.trainable_variables:
            c = v.constraint
            if c is not None:
                v.assign(c(v))

    def _apply_grads(self, grads_and_vars: list[tuple[tf.Tensor, tf.Variable]]) -> None:
        """Опционально клипает по глобальной норме, применяет к оптимизатору, накладывает constraints."""
        if not grads_and_vars:
            return
        if self.grad_clip_norm > 0:
            grads_only = [g for g, _ in grads_and_vars]
            clipped_grads, _ = tf.clip_by_global_norm(grads_only, self.grad_clip_norm)
            grads_and_vars = [
                (g, v) for (_, v), g in zip(grads_and_vars, clipped_grads)
            ]
        self.optimizer.apply_gradients(grads_and_vars)
        self._apply_constraints()

    def _compute_and_apply_grads(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        initial_state: tuple[StateList, StateList] | None = None,
    ) -> dict[str, Any]:
        with tf.GradientTape() as tape:
            output = self.network(
                t_sequence,
                inputs=inputs,
                training=True,
                initial_state=initial_state,
                chunk_length=self.chunk_length,
                chunk_grad=self.chunk_grad,
                _xla_scan=self.jit_compile,
            )
            loss = self.loss_fn(output, self.network)

        grads = tape.gradient(loss, self.network.trainable_variables)
        # grads — до клиппинга; их получают callbacks через logs["grads"].
        grads_and_vars = [
            (g, v)
            for g, v in zip(grads, self.network.trainable_variables)
            if g is not None
        ]
        self._apply_grads(grads_and_vars)
        return {"loss": loss, "grads": grads}

    def _train_step_adjoint(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        initial_state: tuple[StateList, StateList] | None = None,
    ) -> dict[str, Any]:
        """Train step using AdjointSolver (memory-efficient gradients).

        initial_state передаётся в AdjointSolver.compute_gradients и влияет
        и на прямой прогон, и на backward (state_info строится от него).
        Градиенты stability-штрафа считаются от состояния по умолчанию
        (см. AdjointSolver.compute_gradients).
        """
        target = self._extract_targets(self.loss_fn)
        solver = self._get_adjoint_solver()
        grads, variables, output = solver.compute_gradients(
            t_sequence,
            inputs,
            target,
            self.loss_fn,
            initial_state=initial_state,
        )

        loss = self.loss_fn(output, self.network)
        grads_and_vars = [(g, v) for g, v in zip(grads, variables) if g is not None]
        self._apply_grads(grads_and_vars)
        return {"loss": loss, "grads": grads}

    def train_step(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        initial_state: tuple[StateList, StateList] | None = None,
    ) -> dict[str, Any]:
        if self.grad_method == "adjoint":
            return self._train_step_adjoint(t_sequence, inputs, initial_state)
        if self._compiled_train_step is not None:
            return self._compiled_train_step(t_sequence, inputs, initial_state)
        return self._compute_and_apply_grads(t_sequence, inputs, initial_state)

    def fit(
        self,
        t_sequence: TensorType,
        inputs: TensorType | None = None,
        epochs: int = 10,
        callbacks: list | None = None,
        verbose: int = 1,
        initial_state: tuple[StateList, StateList] | None = None,
    ) -> TrainingHistory:
        """Обучение на заданное число эпох."""
        history = TrainingHistory(loss_history=[], epochs=epochs)

        for epoch in range(epochs):
            step_result = self.train_step(
                t_sequence, inputs, initial_state=initial_state
            )
            loss_val = float(step_result["loss"])

            if verbose > 0:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {loss_val:.6f}")

            history.loss_history.append(loss_val)

            if callbacks:
                logs: dict[str, Any] = {"loss": loss_val}
                # Градиенты (до клиппинга) получают callbacks, например
                # GradientMonitor читает их из logs["grads"].
                if step_result.get("grads") is not None:
                    logs["grads"] = step_result["grads"]
                for callback in callbacks:
                    if hasattr(callback, "on_epoch_end"):
                        callback.on_epoch_end(epoch, logs)

        self._last_history = history
        return history

    def predict(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        chunk_length: int | None = None,
        chunk_grad: str = "checkpointed",
    ) -> NetworkOutput:
        """Предсказание без обучения.

        chunk_length: None — целый прогон; иначе чанкованный прогон с
        сегментами длины chunk_length (см. NetworkRNN.call).
        """
        return self.network(
            t_sequence,
            inputs=inputs,
            training=False,
            chunk_length=chunk_length,
            chunk_grad=chunk_grad,
        )

    def predict_with_state(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        initial_state: tuple[StateList, StateList] | None = None,
        return_final_state: bool = False,
        chunk_length: int | None = None,
        chunk_grad: str = "checkpointed",
    ) -> NetworkOutput:
        """
        Предсказание с заданным начальным состоянием.

        Args:
            t_sequence: tf.Tensor shape [batch, T, 1] — временная последовательность.
            inputs: tf.Tensor shape [batch, T, total_input_units] — входы.
            initial_state: начальное состояние (pop_states, syn_states).
            chunk_length / chunk_grad: чанкинг прогона (см. NetworkRNN.call).

        Returns:
            NetworkOutput с firing_rates.
        """
        return self.network(
            t_sequence,
            inputs=inputs,
            initial_state=initial_state,
            training=False,
            chunk_length=chunk_length,
            chunk_grad=chunk_grad,
        )

    def save_experiment(self, path: str) -> None:
        """Сохранение состояния эксперимента."""
        os.makedirs(path, exist_ok=True)

        checkpoint_dir = os.path.join(path, "checkpoint")
        checkpoint = tf.train.Checkpoint(
            optimizer=self.optimizer,
            network=self.network,
        )
        checkpoint.save(file_prefix=os.path.join(checkpoint_dir, "ckpt"))

        config_data = {
            "stability_penalty_weight": self.network._stability_penalty_weight,
            "grad_clip_norm": self.grad_clip_norm,
        }
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config_data, f)

        versions_data = {
            "neuraltide": neuraltide.__version__,
            "tensorflow": tf.__version__,
        }
        with open(os.path.join(path, "versions.json"), "w") as f:
            json.dump(versions_data, f)

    @classmethod
    def load_experiment(
        cls,
        path: str,
        network: NetworkRNN,
        loss_fn: CompositeLoss,
        optimizer: tf.keras.optimizers.Optimizer,
    ) -> "Trainer":
        """Загрузка состояния эксперимента."""
        checkpoint_dir = os.path.join(path, "checkpoint")
        checkpoint = tf.train.Checkpoint(
            optimizer=optimizer,
            network=network,
        )
        latest = tf.train.latest_checkpoint(checkpoint_dir)
        if latest is not None:
            checkpoint.restore(latest)

        with open(os.path.join(path, "config.json"), "r") as f:
            config_data = json.load(f)

        trainer = cls(
            network=network,
            loss_fn=loss_fn,
            optimizer=optimizer,
            grad_clip_norm=config_data.get("grad_clip_norm", 1.0),
        )

        return trainer

    def export_results(
        self,
        path_or_fd: str | os.PathLike,
        format: Literal["json", "csv"] = "json",
        include_config: bool = True,
    ) -> None:
        """
        Экспорт результатов оптимизации в файл.

        Args:
            path_or_fd: путь к файлу или файловый дескриптор.
            format: формат вывода — "json" или "csv".
            include_config: включить конфигурацию сети.
        """
        if format == "json":
            self._export_json(path_or_fd, include_config)
        elif format == "csv":
            self._export_csv(path_or_fd)
        else:
            raise ValueError(f"Unknown format: {format}")

    def _export_json(self, path_or_fd: str | os.PathLike, include_config: bool) -> None:
        results = {
            "trainable_variables": [],
            "loss_history": [],
        }

        for v in self.network.trainable_variables:
            results["trainable_variables"].append(
                {
                    "name": v.name,
                    "value": v.numpy().tolist(),
                }
            )

        if hasattr(self, "_last_history"):
            results["loss_history"] = self._last_history.loss_history

        if include_config:
            results["config"] = self._get_config()

        if isinstance(path_or_fd, (str, os.PathLike)):
            with open(path_or_fd, "w") as f:
                json.dump(results, f, indent=2)
        else:
            json.dump(results, path_or_fd, indent=2)

    def _export_csv(self, path_or_fd: str | os.PathLike) -> None:
        rows = []

        rows.append(["name", "value"])

        for v in self.network.trainable_variables:
            rows.append([v.name, v.numpy().tolist()])

        if isinstance(path_or_fd, (str, os.PathLike)):
            with open(path_or_fd, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(rows)
        else:
            writer = csv.writer(path_or_fd)
            writer.writerows(rows)

    def _get_config(self) -> dict:
        config = {}

        for name, pop in self.network._graph._populations.items():
            config[f"pop_{name}"] = {}
            spec = pop.parameter_spec
            for param_name in spec:
                if hasattr(pop, param_name):
                    param = getattr(pop, param_name)
                    value = param.numpy().tolist()
                    config[f"pop_{name}"][param_name] = value

        for name, entry in self.network._graph._synapses.items():
            config[f"syn_{name}"] = {}
            syn = entry.model
            spec = syn.parameter_spec
            for param_name in spec:
                if hasattr(syn, param_name):
                    param = getattr(syn, param_name)
                    value = param.numpy().tolist()
                    config[f"syn_{name}"][param_name] = value

        return config
