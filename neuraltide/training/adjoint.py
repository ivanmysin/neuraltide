"""
Adjoint state method for gradient computation.

This module provides an alternative to BPTT for computing gradients,
with reduced memory requirements for long sequences.

Memory strategy (O(1) Python objects w.r.t. T):
  - Forward pass: compiled tf.scan returns stacked [T, batch, ...] tensors
  - Backward pass: slices stacked tensors on-the-fly per step
  - No Python list-of-tuples for state trajectory; no pre-sliced target dicts

Discrete adjoint: uses tf.GradientTape per step (autodiff through integrator).

Integration modes (network.integration_mode):
  - 'split' (default): отдельные шаги синапсов и популяций.
  - 'network': единый network-wide шаг интегратора (step_network). Discrete
    adjoint работает (дифференцирует тот же _step_fn, что и прямой прогон).
    Ограничение stability-штрафа: step_network не аккумулирует
    per-step local error, поэтому градиенты StabilityPenalty в этом режиме
    тождественно нулевые (см. AdjointSolver._stability_gradients).

Loss convention: per_step_loss возвращает аддитивный вклад временного шага,
полная loss ≡ sum_t per_step_loss (нормировка 1/T внутри per_step_loss
потерь, а не в adjoint-циклах).
"""

import warnings
from typing import Dict, List, Tuple, Optional

import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.network import (
    NetworkRNN,
    NetworkOutput,
    _step_fn,
    unpack_state,
    get_firing_rates,
)
from neuraltide.core.types import TensorType, StateList
from neuraltide.integrators.base import BaseIntegrator
from neuraltide.training.losses import BaseLoss, CompositeLoss


def _sanitise(name: str) -> str:
    return name.replace("/", "_").replace(":", "_").replace(".", "_")


def _extract_masks(loss_fn: BaseLoss) -> Optional[Dict[str, TensorType]]:
    """Собирает маски термов потери в один dict {pop_name: mask_tensor}."""
    terms = loss_fn.terms if isinstance(loss_fn, CompositeLoss) else [(1.0, loss_fn)]
    masks: Dict[str, TensorType] = {}
    for _, sub in terms:
        m = getattr(sub, "mask", None)
        if m:
            masks.update(m)
    return masks or None


def _slice_mask_step(
    mask_dict: Optional[Dict[str, TensorType]], t: TensorType
) -> Optional[Dict[str, TensorType]]:
    """Срез масок на шаг t; маски без временной оси передаются как есть."""
    if mask_dict is None:
        return None
    out = {}
    for name, m in mask_dict.items():
        out[name] = m[:, t, :] if m.shape.rank == 3 else m
    return out


class AdjointSolver(tf.Module):
    """
    Solves adjoint state method for gradient computation.

    Inherits from tf.Module so that @tf.function methods correctly track
    trainable Variable reads (preventing them from being baked as constants).

    Args:
        network: NetworkRNN instance.
        integrator: integrator to use (defaults to network's integrator).

    The solver captures network.integration_mode (default 'split') and
    replays it in every _step_fn call of the backward loop, so the discrete
    adjoint differentiates exactly the step used by the forward pass.
    """

    def __init__(
        self,
        network: NetworkRNN,
        integrator: Optional[BaseIntegrator] = None,
    ):
        super().__init__()
        self._network = network
        self._graph = network._graph
        self._integrator = integrator if integrator is not None else network._integrator
        self._integration_mode = getattr(network, "integration_mode", "split")

        self._trainable = [v for v in network.trainable_variables if v.trainable]
        for v in self._trainable:
            setattr(self, "v_" + _sanitise(v.name), v)

        trainable_set = set(id(v) for v in self._trainable)
        self._trainable_to_grad_idx: Dict[int, int] = {}
        for i, v in enumerate(network.trainable_variables):
            if id(v) in trainable_set:
                self._trainable_to_grad_idx[id(v)] = len(self._trainable_to_grad_idx)

    # ── Forward pass (compiled scan, O(1) Python objects) ────────────────────

    def forward_pass(
        self,
        t_sequence: TensorType,
        inputs: Optional[TensorType] = None,
        initial_state: Optional[Tuple[StateList, StateList]] = None,
    ) -> Tuple[
        NetworkOutput,
        Tuple[StateList, StateList],
        Tuple[StateList, StateList, List[TensorType], List[TensorType]],
    ]:
        if t_sequence.shape.rank == 2:
            t_sequence = t_sequence[:, :, tf.newaxis]

        if inputs is None:
            inputs = tf.zeros(
                [tf.shape(t_sequence)[0], tf.shape(t_sequence)[1], 0],
                dtype=neuraltide.config.get_dtype(),
            )

        batch_size = int(t_sequence.shape[0])

        if initial_state is None:
            init_pop, init_syn = self._network.get_initial_state(batch_size)
        else:
            init_pop, init_syn = initial_state

        (all_rates, stability_loss, final_pop, final_syn, pop_stacked, syn_stacked) = (
            self._network._scan_forward_states(
                t_sequence, tuple(init_pop), tuple(init_syn), inputs=inputs
            )
        )

        final_state = (list(final_pop), list(final_syn))

        output = NetworkOutput(
            firing_rates=all_rates,
            stability_loss=stability_loss,
            final_state=final_state,
        )
        return (
            output,
            final_state,
            (list(init_pop), list(init_syn), pop_stacked, syn_stacked),
        )

    def _build_state_full(
        self,
        init_pop: StateList,
        init_syn: StateList,
        pop_stacked: List[TensorType],
        syn_stacked: List[TensorType],
    ) -> Tuple[Tuple[TensorType, ...], Tuple[TensorType, ...]]:
        pop_full = tuple(
            tf.concat([[init_pop[i]], pop_stacked[i]], axis=0)
            for i in range(len(pop_stacked))
        )
        syn_full = tuple(
            tf.concat([[init_syn[i]], syn_stacked[i]], axis=0)
            for i in range(len(syn_stacked))
        )
        return pop_full, syn_full

    # ── Compiled forward-only step ───────────────────────────────────────────

    @tf.function
    def _forward_only(
        self,
        pop_tup: Tuple[TensorType, ...],
        syn_tup: Tuple[TensorType, ...],
        t_val: TensorType,
        input_rates_step: Dict[str, TensorType],
        target_dict: Dict[str, TensorType],
        mask_dict: Optional[Dict[str, TensorType]],
        loss_fn_obj: BaseLoss,
        dtype: tf.DType,
    ) -> Tuple[
        Tuple[TensorType, ...],
        Tuple[TensorType, ...],
        Dict[str, TensorType],
        TensorType,
    ]:
        # integration_mode захвачен из self при трейсе (Python-константа):
        # сигнатура tf.function не меняется, backward дифференцирует тот же
        # шаг, что и прямой прогон сети.
        new_pop, new_syn, _ = _step_fn(
            (pop_tup, syn_tup, tf.constant([0.0], dtype=dtype)),
            t_val,
            input_rates_step,
            self._graph,
            self._integrator,
            integration_mode=self._integration_mode,
        )
        npl = list(new_pop)
        nsl = list(new_syn)

        npd, _ = unpack_state(self._graph, npl, nsl)
        y_dict = get_firing_rates(self._graph, npd)

        # per_step_loss возвращает аддитивный вклад шага (полная loss ==
        # сумма вкладов); делить на T здесь не нужно — нормировка внутри
        # per_step_loss потерь.
        l_t1 = loss_fn_obj.per_step_loss(y_dict, target_dict, mask=mask_dict)

        return new_pop, new_syn, y_dict, l_t1

    # ── Compiled backward loop (discrete adjoint) ────────────────────────────

    @tf.function
    def _compiled_backward_loop(
        self,
        pop_full: Tuple[TensorType, ...],
        syn_full: Tuple[TensorType, ...],
        t_sequence: TensorType,
        inputs_T: TensorType,
        target: Dict[str, TensorType],
        mask_dict: Optional[Dict[str, TensorType]],
        loss_fn_obj: BaseLoss,
        dtype: tf.DType,
    ) -> List[TensorType]:
        n_pop = len(pop_full)
        n_syn = len(syn_full)

        lam_pop = tuple(tf.zeros_like(s[0]) for s in pop_full)
        lam_syn = tuple(tf.zeros_like(s[0]) for s in syn_full)
        dtheta_acc = tuple(tf.zeros_like(v) for v in self._trainable)

        T = int(t_sequence.shape[1])

        def cond(counter, lp, ls, da):
            return counter >= 0

        def body(counter, lp, ls, da):
            t = counter

            pop_t = tuple(s[t] for s in pop_full)
            syn_t = tuple(s[t] for s in syn_full)
            t_val = tf.squeeze(t_sequence[:, t, :], axis=1)

            # Slice inputs at this time step
            input_step = {}
            for name in self._graph._input_names:
                offset = self._graph._input_offsets[name]
                size = self._graph._external_inputs[name]
                input_step[name] = inputs_T[t, :, offset : offset + size]

            target_t = {name: t_tensor[:, t, :] for name, t_tensor in target.items()}
            mask_t = _slice_mask_step(mask_dict, t)

            pop_list = list(pop_t)
            syn_list = list(syn_t)
            all_src = pop_list + syn_list + self._trainable

            with tf.GradientTape() as tape:
                tape.watch(pop_list)
                tape.watch(syn_list)

                new_pop, new_syn, y_dict, l_t1 = self._forward_only(
                    pop_t,
                    syn_t,
                    t_val,
                    input_step,
                    target_t,
                    mask_t,
                    loss_fn_obj,
                    dtype,
                )

                npl = list(new_pop)
                nsl = list(new_syn)
                lpl = list(lp)
                lsl = list(ls)

                proxy = sum(tf.reduce_sum(p * lm) for p, lm in zip(npl, lpl)) + sum(
                    tf.reduce_sum(s * lm) for s, lm in zip(nsl, lsl)
                )
                combined = proxy + l_t1

            grads = tape.gradient(combined, all_src, unconnected_gradients="zero")

            new_lp = tuple(grads[:n_pop])
            new_ls = tuple(grads[n_pop : n_pop + n_syn])
            ds = grads[n_pop + n_syn :]

            new_da = tuple(a + g for a, g in zip(da, ds))

            return counter - 1, new_lp, new_ls, new_da

        _, _, _, dtheta_acc = tf.while_loop(
            cond,
            body,
            (tf.constant(T - 1, dtype=tf.int32), lam_pop, lam_syn, dtheta_acc),
            parallel_iterations=1,
        )

        return list(dtheta_acc)

    # ── Backward pass ────────────────────────────────────────────────────────

    def backward_pass(
        self,
        t_sequence: TensorType,
        inputs: TensorType,
        state_info: Tuple[StateList, StateList, List[TensorType], List[TensorType]],
        target: Dict[str, TensorType],
        loss_fn: BaseLoss,
    ) -> List[TensorType]:
        if t_sequence.shape.rank == 2:
            t_sequence = t_sequence[:, :, tf.newaxis]

        init_pop, init_syn, pop_stacked, syn_stacked = state_info
        dtype = neuraltide.config.get_dtype()
        variables = self._network.trainable_variables

        pop_full, syn_full = self._build_state_full(
            init_pop, init_syn, pop_stacked, syn_stacked
        )

        # Pre-transpose inputs: [batch, T, total] -> [T, batch, total]
        inputs_T = tf.transpose(inputs, [1, 0, 2])

        # Маски термов потери (если заданы) — adjoint использует точные
        # срезы на шаг t, чтобы оптимизировать ту же функцию, что и BPTT.
        mask_dict = _extract_masks(loss_fn)

        dtheta_step_list = self._compiled_backward_loop(
            pop_full,
            syn_full,
            t_sequence,
            inputs_T,
            target,
            mask_dict,
            loss_fn,
            dtype,
        )

        grad_list: List[TensorType] = list(dtheta_step_list)
        return [
            grad_list[self._trainable_to_grad_idx[id(v)]]
            if id(v) in self._trainable_to_grad_idx
            else tf.zeros_like(v)
            for v in variables
        ]

    # ── Stability gradients ──────────────────────────────────────────────────

    @tf.function
    def _stab_forward_step(
        self,
        pop_tup: Tuple[TensorType, ...],
        syn_tup: Tuple[TensorType, ...],
        stab_acc: TensorType,
        t_val: TensorType,
        dtype: tf.DType,
    ) -> Tuple[Tuple[TensorType, ...], Tuple[TensorType, ...], TensorType]:
        """Один шаг короткого прогона для градиентов stability-штрафа.

        Идёт через тот же integration_mode, что и основной adjoint. В режиме
        'network' _step_fn возвращает stab_acc неизменным (step_network не
        аккумулирует per-step local error), поэтому stability_loss такого
        прогона тождественно ноль и градиенты вырождаются в нули — ограничение
        документировано в _stability_gradients.
        """
        # Provide zero input rates for all external inputs
        input_step = {}
        for name in self._graph._input_names:
            n = self._graph._external_inputs[name]
            input_step[name] = tf.zeros([1, n], dtype=dtype)
        return _step_fn(
            (pop_tup, syn_tup, stab_acc),
            t_val,
            input_step,
            self._graph,
            self._integrator,
            integration_mode=self._integration_mode,
        )

    # ── Compute gradients ────────────────────────────────────────────────────

    def compute_gradients(
        self,
        t_sequence: TensorType,
        inputs: Optional[TensorType],
        target: Dict[str, TensorType],
        loss_fn: BaseLoss,
        initial_state: Optional[Tuple[StateList, StateList]] = None,
    ) -> Tuple[List[TensorType], List[tf.Variable], NetworkOutput]:
        """
        Вычисляет градиенты потери через adjoint-метод.

        Args:
            t_sequence: временная последовательность [batch, T, 1].
            inputs: упакованные внешние входы [batch, T, total_input_units].
                None (переданный явно) допустим при отсутствии
                объявленных входов — материализуется тензор нулевой
                ширины [batch, T, 0].
            target: целевые траектории {name: [batch, T, n]}.
            loss_fn: потеря с per_step_loss (аддитивная конвенция:
                полная loss == sum_t per_step_loss).
            initial_state: опциональное начальное состояние
                (pop_states, syn_states). Передаётся в forward_pass.

        Returns:
            (grads, variables, output): градиенты по trainable_variables
            сети (до клиппинга), сами переменные и прямой прогон.

        Note:
            Градиенты StabilityPenalty вычисляются отдельным коротким
            прогоном и всегда стартуют из состояния по умолчанию сети
            (self._network.get_initial_state) — initial_state на них не
            влияет. Шаг этого прогона идёт через integration_mode сети;
            в режиме 'network' step_network не аккумулирует per-step local
            error, поэтому градиенты stability-штрафа тождественно нулевые
            (с предупреждением UserWarning, см. _stability_gradients).
        """
        if t_sequence.shape.rank == 2:
            t_sequence = t_sequence[:, :, tf.newaxis]

        if inputs is None:
            inputs = tf.zeros(
                [tf.shape(t_sequence)[0], tf.shape(t_sequence)[1], 0],
                dtype=neuraltide.config.get_dtype(),
            )

        output, _, state_info = self.forward_pass(
            t_sequence, inputs, initial_state=initial_state
        )

        variables = self._network.trainable_variables

        if isinstance(loss_fn, CompositeLoss):
            main_loss_obj, stab_terms = self._split_composite_loss(loss_fn)
        else:
            main_loss_obj = loss_fn
            stab_terms = []

        if main_loss_obj is not None:
            main_grads = self.backward_pass(
                t_sequence, inputs, state_info, target, main_loss_obj
            )
        else:
            main_grads = [tf.zeros_like(v) for v in variables]

        if stab_terms:
            total_stab_weight = sum(w for w, _ in stab_terms)
            stab_grads = self._stability_gradients()
            total_grads = [
                mg + sg * total_stab_weight for mg, sg in zip(main_grads, stab_grads)
            ]
        else:
            total_grads = main_grads

        return total_grads, variables, output

    @staticmethod
    def _split_composite_loss(
        loss_fn: CompositeLoss,
    ) -> Tuple[Optional[BaseLoss], List[Tuple[float, BaseLoss]]]:
        from neuraltide.training.losses import StabilityPenalty

        main_terms = [
            (w, loss)
            for w, loss in loss_fn.terms
            if not isinstance(loss, StabilityPenalty)
        ]
        stab_terms = [
            (w, loss) for w, loss in loss_fn.terms if isinstance(loss, StabilityPenalty)
        ]

        if not main_terms:
            return None, stab_terms

        if len(main_terms) == 1 and main_terms[0][0] == 1.0:
            return main_terms[0][1], stab_terms

        return CompositeLoss(main_terms), stab_terms

    def _stability_gradients(self) -> List[TensorType]:
        """
        Градиенты StabilityPenalty отдельным коротким прогоном.

        Прямой прогон идёт через integration_mode сети (тот же режим, что и
        в основном adjoint). Ограничение режима 'network': step_network не
        возвращает per-step local error, _step_fn пробрасывает stab_acc
        неизменным, поэтому stability_loss прогона тождественно ноль и все
        градиенты вырождаются в нули (штраф не даёт градиентного сигнала).
        Это честное поведение — фиктивный градиент не выдумывается; выдаётся
        UserWarning. В режиме 'split' поведение прежнее.
        """
        variables = self._network.trainable_variables
        dtype = neuraltide.config.get_dtype()

        if self._integration_mode == "network":
            warnings.warn(
                "integration_mode='network': step_network does not accumulate "
                "per-step local errors, so stability gradients are identically "
                "zero and the stability penalty contributes no gradient signal. "
                "Use integration_mode='split' for stability-penalty gradients.",
                UserWarning,
                stacklevel=2,
            )

        batch_size = 1
        init_pop, init_syn = self._network.get_initial_state(batch_size)
        pop_states = tuple(init_pop)
        syn_states = tuple(init_syn)
        stability_acc = tf.zeros([1], dtype=dtype)

        t_val = tf.constant(
            self._graph.dt,
            dtype=dtype,
        )

        with tf.GradientTape() as tape:
            for _ in range(10):
                pop_states, syn_states, stability_acc = self._stab_forward_step(
                    pop_states, syn_states, stability_acc, t_val, dtype
                )
            stability_loss = tf.reduce_mean(stability_acc)

        grads = tape.gradient(stability_loss, variables)

        return [
            g if g is not None else tf.zeros_like(v) for g, v in zip(grads, variables)
        ]
