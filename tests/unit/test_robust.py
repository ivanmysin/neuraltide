"""
Тесты P2 robust/adaptive losses (этап P2 дорожной карты, раздел 7.3).

Покрываются:
- kind 'cauchy' / 'tukey' против эталонных psi (numpy), residual
  reconstruction 0.5*||r||^2 == loss, per-step/full эквивалентность с масками
  (включая float64);
- ObservationSpec.weight как 0-d Tensor/Variable (и валидация);
- PCGrad: антагонистические градиенты дают известную проекцию; seed-вариант
  (оригинальный случайно-упорядоченный PCGrad Yu et al. 2020): тип seed,
  воспроизводимость, конфликтующая пара без направлений роста, сверка на
  3+ задачах с ручной эталонной реализацией схемы статьи и отличие от
  детерминированной batch-модификации; проброс projector_kwargs через
  balanced_gradient/balanced_train (включая baseline-прогон) и сохранение
  kwargs в config;
- CAGrad: точное решение на двух градиентах, контроль прогресса через c;
- стратегии весов: UncertaintyWeighting реагирует на шум потерь, GradNorm
  выравнивает взвешенные нормы, FixedWeights/SelfAdaptiveWeights, JSON
  state_dict/load_state_dict;
- balanced_gradient: losses == evaluate().components, взвешенная сумма
  градиентов против value_and_gradient, guard памяти (UserWarning при
  >=4 компонентах на длинном скане — positive/negative, включая
  t_sequence ранга 2 [B, T] — полевой формат конфигурации падения),
  guard adjoint/Trainer, ошибки некомпонентного objective, валидация
  projector_kwargs;
- adaptive_window_sampler: выбор окна с большим остатком, изменение маски
  focused view, неприкосновенность исходных спецификаций;
- balanced_train на малой L0-задаче: сходимость, непустая weight_history,
  baseline в notes/result, history_path, сериализация BalancedResult,
  projector_kwargs пробрасывается в основной и baseline-прогоны.

Сетевые тесты используют L0-фикстуру conftest (WilsonCowan 1 юнит +
StaticSynapse от ConstantRate) в float64; синтетика (проекторы, стратегии)
без сети.
"""

import json
import os
import warnings

import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config
import neuraltide.optimization.robust as robust_module
from neuraltide.core.network import NetworkOutput
from neuraltide.inputs import ConstantRateGenerator
from neuraltide.optimization import (
    CalibrationProblem,
    ObservationSpec,
    ResidualLoss,
)
from neuraltide.optimization.robust import (
    AdaptiveWindowFocus,
    BalancedResult,
    FixedWeights,
    GradNormWeights,
    SelfAdaptiveWeights,
    UncertaintyWeighting,
    adaptive_window_sampler,
    balanced_gradient,
    balanced_train,
    cagrad_project,
    pcgrad_project,
)

T = 6
N = 3


@pytest.fixture(autouse=True)
def f64_dtype(reset_dtype):
    """Синтетика файла считает в float64 (после сброса conftest)."""
    neuraltide.config.set_dtype(tf.float64)
    yield


def _rates(rng, scale=5.0, offset=5.0):
    return (offset + scale * rng.standard_normal((1, T, N))).astype(np.float64)


def _predictions(rates) -> NetworkOutput:
    return NetworkOutput(
        firing_rates={"pop": tf.constant(rates)},
        stability_loss=tf.constant(0.0, dtype=neuraltide.config.get_dtype()),
        final_state=([], []),
    )


def _ref_psi(e: np.ndarray, kind: str, scale: float) -> np.ndarray:
    """Эталонные psi для cauchy/tukey на numpy."""
    if kind == "cauchy":
        return 0.5 * scale**2 * np.log1p((e / scale) ** 2)
    return np.where(
        np.abs(e) <= scale,
        scale**2 / 6.0 * (1.0 - (1.0 - (e / scale) ** 2) ** 3),
        scale**2 / 6.0,
    )


def _sum_per_step(loss, rates, target, mask=None):
    total = tf.constant(0.0, dtype=neuraltide.config.get_dtype())
    for t in range(T):
        rates_t = {"pop": rates[:, t, :]}
        target_t = {name: value[:, t, :] for name, value in target.items()}
        mask_t = None
        if mask is not None:
            mask_t = {name: value[:, t, :] for name, value in mask.items()}
        total += loss.per_step_loss(rates_t, target_t, mask=mask_t)
    return float(total)


def _build_f64(l0_factory) -> CalibrationProblem:
    """L0-задача в float64."""
    neuraltide.config.set_dtype(tf.float64)
    network, space, t_seq, inputs, loss = l0_factory()
    return CalibrationProblem(network, space, t_seq, inputs=inputs, objective=loss)


def _two_component_problem(problem: CalibrationProblem) -> CalibrationProblem:
    """
    Двухкомпонентный objective поверх L0: «early» — первая половина горизонта,
    «late» — вторая (комплементарные маски, одна целевая траектория).
    """
    target = problem.objective.observations[0].target
    T_full = int(target.shape[1])
    half = T_full // 2
    dtype = neuraltide.config.get_dtype()
    mask_early = np.zeros((1, T_full, 1), dtype=np.float64)
    mask_early[0, :half, 0] = 1.0
    mask_late = np.zeros((1, T_full, 1), dtype=np.float64)
    mask_late[0, half:, 0] = 1.0
    loss = ResidualLoss(
        [
            ObservationSpec(
                name="early",
                population="exc",
                target=target,
                mask=tf.constant(mask_early, dtype=dtype),
            ),
            ObservationSpec(
                name="late",
                population="exc",
                target=target,
                mask=tf.constant(mask_late, dtype=dtype),
            ),
        ]
    )
    return problem.with_objective(loss)


def _many_component_problem(
    problem: CalibrationProblem,
    n_steps: int,
    n_components: int,
    *,
    batch: int = 1,
    time_rank3: bool = True,
) -> CalibrationProblem:
    """
    Та же сеть/пространство, но протокол длины n_steps и objective из
    n_components ObservationSpec — для guard-тестов памяти
    balanced_gradient (риск ~ число компонент × длина скана × батч).
    time_rank3=False хранит t_sequence ранга 2 [batch, T] (допустимый
    формат пакета; NetworkRNN авто-расширяет до [batch, T, 1]).
    """
    network = problem.network
    dtype = neuraltide.config.get_dtype()
    dt = float(network._graph.dt)
    t_np = (np.arange(n_steps) * dt)[None, :] * np.ones((batch, n_steps))
    if time_rank3:
        t_seq = tf.constant(t_np[..., None], dtype=dtype)
    else:
        t_seq = tf.constant(t_np, dtype=dtype)
    gen = ConstantRateGenerator(dt=dt, params={"rate": 10.0})
    inputs = network._graph.pack_inputs({"in": gen(t_seq)})
    target = network(t_seq, inputs=inputs).firing_rates["exc"]
    observations = [
        ObservationSpec(
            name=f"obs{i}",
            population="exc",
            target=target + 0.05 * i,
            sigma=2.0,
        )
        for i in range(n_components)
    ]
    return CalibrationProblem(
        network,
        problem.parameter_space,
        t_seq,
        inputs=inputs,
        objective=ResidualLoss(observations),
    )


# ---------------------------------------------------------------------------
# Cauchy / Tukey
# ---------------------------------------------------------------------------


class TestRobustKinds:
    @pytest.mark.parametrize("kind", ["cauchy", "tukey"])
    @pytest.mark.parametrize("scale", [0.5, 1.3, 3.0])
    def test_matches_reference_psi(self, kind, scale):
        rng = np.random.default_rng(11)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        sigma, weight = 1.4, 0.6
        mask = (rng.uniform(size=(1, T, N)) > 0.4).astype(np.float64)
        spec = ObservationSpec(
            name="o",
            population="pop",
            target=target,
            kind=kind,
            scale=scale,
            sigma=sigma,
            weight=weight,
            mask=mask,
        )
        loss = ResidualLoss([spec])
        value = float(loss(_predictions(rates), None))
        e = rates - target
        psi = _ref_psi(e, kind, scale)
        ref = weight * float((mask * psi).sum()) / (float(mask.sum()) * sigma**2)
        assert value == pytest.approx(ref, rel=1e-10)

    def test_tukey_saturation(self):
        # при |e| > c вклад константен: loss совпадает для 2c и 10c
        c = 1.0
        rates = np.zeros((1, T, N), dtype=np.float64)
        target_far = np.full((1, T, N), 10.0 * c, dtype=np.float64)
        target_thr = np.full((1, T, N), 2.0 * c, dtype=np.float64)
        loss_a = ResidualLoss(
            [
                ObservationSpec(
                    name="o", population="pop", target=target_far, kind="tukey", scale=c
                )
            ]
        )
        loss_b = ResidualLoss(
            [
                ObservationSpec(
                    name="o", population="pop", target=target_thr, kind="tukey", scale=c
                )
            ]
        )
        assert float(loss_a(_predictions(rates), None)) == pytest.approx(
            float(loss_b(_predictions(rates), None)), rel=1e-10
        )
        # без маски norm = tf.size(target) = T*N, sum(psi) = T*N*(c^2/6)
        ref = c**2 / 6.0
        assert float(loss_a(_predictions(rates), None)) == pytest.approx(ref, rel=1e-10)

    @pytest.mark.parametrize("kind", ["cauchy", "tukey"])
    def test_residual_reconstruction(self, kind):
        rng = np.random.default_rng(12)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        mask = (rng.uniform(size=(1, T, N)) > 0.4).astype(np.float64)
        spec = ObservationSpec(
            name="o",
            population="pop",
            target=target,
            kind=kind,
            scale=1.1,
            sigma=1.3,
            weight=0.8,
            mask=mask,
        )
        loss = ResidualLoss([spec])
        pred = _predictions(rates)
        r = np.asarray(loss.residual(pred))
        assert 0.5 * float(r @ r) == pytest.approx(float(loss(pred, None)), rel=1e-10)

    @pytest.mark.parametrize("kind", ["cauchy", "tukey"])
    def test_full_equals_sum_per_step_with_mask_slices(self, kind):
        rng = np.random.default_rng(13)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        mask = (rng.uniform(size=(1, T, N)) > 0.4).astype(np.float64)
        spec = ObservationSpec(
            name="o", population="pop", target=target, kind=kind, scale=0.9, mask=mask
        )
        loss = ResidualLoss([spec])
        full = float(loss(_predictions(rates), None))
        stepped = _sum_per_step(loss, rates, loss.target, mask={"o": mask})
        assert full == pytest.approx(stepped, rel=1e-10)

    @pytest.mark.parametrize("kind", ["cauchy", "tukey"])
    def test_float64_dtype(self, kind):
        neuraltide.config.set_dtype(tf.float64)
        rng = np.random.default_rng(14)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        spec = ObservationSpec(
            name="o", population="pop", target=target, kind=kind, scale=2.0
        )
        loss = ResidualLoss([spec])
        value = loss(_predictions(rates), None)
        assert value.dtype == tf.float64

    def test_bad_scale(self):
        with pytest.raises(ValueError, match="scale"):
            ObservationSpec(
                name="o",
                population="pop",
                target=np.zeros((1, T, N)),
                kind="cauchy",
                scale=0.0,
            )


class TestTensorWeight:
    def test_weight_as_zero_dim_tensor_matches_float(self):
        rng = np.random.default_rng(15)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        loss_float = ResidualLoss(
            [ObservationSpec(name="o", population="pop", target=target, weight=2.5)]
        )
        loss_tensor = ResidualLoss(
            [
                ObservationSpec(
                    name="o",
                    population="pop",
                    target=target,
                    weight=tf.constant(2.5, dtype=neuraltide.config.get_dtype()),
                )
            ]
        )
        assert float(loss_tensor(_predictions(rates), None)) == pytest.approx(
            float(loss_float(_predictions(rates), None)), rel=1e-10
        )

    def test_weight_as_variable(self):
        rng = np.random.default_rng(16)
        rates, target = _rates(rng), _rates(rng, offset=6.0)
        w = tf.Variable(1.0, dtype=neuraltide.config.get_dtype())
        spec = ObservationSpec(name="o", population="pop", target=target, weight=w)
        loss = ResidualLoss([spec])
        before = float(loss(_predictions(rates), None))
        w.assign(3.0)
        after = float(loss(_predictions(rates), None))
        assert after == pytest.approx(3.0 * before, rel=1e-10)

    def test_tensor_weight_validation(self):
        target = np.zeros((1, T, N))
        with pytest.raises(ValueError, match="0-d"):
            ObservationSpec(
                name="o", population="pop", target=target, weight=tf.ones(2)
            )
        with pytest.raises(ValueError, match="non-negative"):
            ObservationSpec(
                name="o",
                population="pop",
                target=target,
                weight=tf.constant(-1.0, dtype=neuraltide.config.get_dtype()),
            )


# ---------------------------------------------------------------------------
# PCGrad / CAGrad
# ---------------------------------------------------------------------------


class TestPCGrad:
    def test_antagonistic_pair_gives_zero(self):
        # g1=(1,0), g2=(-1,0): каждый проецируется в ноль
        out = pcgrad_project({"a": np.array([1.0, 0.0]), "b": np.array([-1.0, 0.0])})
        assert np.allclose(out, [0.0, 0.0], atol=1e-12)

    def test_known_projection_mixed(self):
        # g1=(2,0), g2=(-1,0.5) — проекции (0.4,0.8) и (0,0.5), mean (0.2,0.65)
        out = pcgrad_project([np.array([2.0, 0.0]), np.array([-1.0, 0.5])])
        assert np.allclose(out, [0.2, 0.65], atol=1e-12)

    def test_no_conflict_unchanged(self):
        out = pcgrad_project({"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])})
        assert np.allclose(out, [0.5, 0.5], atol=1e-12)

    def test_single_gradient_unchanged(self):
        g = np.array([1.0, -2.0, 3.0])
        assert np.allclose(pcgrad_project({"only": g}), g, atol=1e-12)

    def test_validation(self):
        with pytest.raises(ValueError, match="shapes"):
            pcgrad_project([np.zeros(2), np.zeros(3)])
        with pytest.raises(ValueError, match="at least one"):
            pcgrad_project([])

    def test_seed_type_validation(self):
        with pytest.raises(TypeError, match="seed"):
            pcgrad_project([np.ones(2)], seed="abc")
        # numpy-целые допустимы
        out = pcgrad_project([np.ones(2)], seed=np.int64(0))
        assert out.shape == (2,)

    def test_seeded_reproducible(self):
        rng = np.random.default_rng(3)
        gs = [rng.standard_normal(5) for _ in range(4)]
        first = pcgrad_project(gs, seed=0)
        # глобальное состояние np.random не должно влиять: seed полностью
        # определяет последовательность перестановок
        np.random.seed(123)
        np.random.standard_normal(11)
        second = pcgrad_project(gs, seed=0)
        np.testing.assert_allclose(first, second, rtol=1e-14, atol=1e-14)

    def test_seeded_conflicting_pair_nonnegative(self):
        # g1·g2 < 0; для пары задач результат seed-версии не зависит от
        # случайного порядка j (внутри каждого i остальная одна задача),
        # поэтому свойство проверяем при seed=0.
        g1 = np.array([1.0, 0.0])
        g2 = np.array([-0.5, 1.0])
        assert float(g1 @ g2) < 0.0
        out = pcgrad_project([g1, g2], seed=0)
        # объединённый градиент не является направлением роста ни одной
        # из двух задач
        assert float(g1 @ out) >= -1e-12
        assert float(g2 @ out) >= -1e-12
        np.testing.assert_allclose(
            out, pcgrad_project([g1, g2], seed=0), rtol=1e-14, atol=1e-14
        )

    def test_sequential_differs_from_batch_and_matches_reference(self):
        # Три задачи с конфликтами всех пар (попарные скалярные произведения
        # < 0): порядок перебора j меняет результат, поэтому случайно-
        # упорядоченный вариант статьи отличен от детерминированного
        # batch-варианта, а разные seed дают разные перестановки.
        root3_2 = np.sqrt(3.0) / 2.0
        gs = [
            np.array([1.0, 0.0]),
            np.array([-0.5, root3_2]),
            np.array([-0.5, -root3_2]),
        ]
        assert all(
            float(gs[i] @ gs[j]) < 0.0 for i in range(3) for j in range(i + 1, 3)
        )
        out_seq = pcgrad_project(gs, seed=0)
        # эталон: независимая ручная реализация оригинальной схемы статьи
        ref = _pcgrad_paper_reference(gs, seed=0)
        np.testing.assert_allclose(out_seq, ref, rtol=1e-12, atol=1e-12)
        # seed-вариант отличается от batch (фиксированный порядок j=0..n-1)
        assert np.linalg.norm(out_seq - pcgrad_project(gs)) > 1e-9
        # разные seed дают разные результаты (порядок пар имеет значение)
        assert np.linalg.norm(out_seq - pcgrad_project(gs, seed=1)) > 1e-9

    @pytest.mark.parametrize("data_seed", [5, 6, 7])
    @pytest.mark.parametrize("n_tasks", [3, 4, 5])
    def test_seeded_matches_paper_reference_on_multiple_tasks(self, data_seed, n_tasks):
        # Контроль C5 на 3+ задачах: seed-вариант — оригинальная схема
        # Yu et al. 2020 (случайный порядок j при проекциях против
        # ИСХОДНЫХ g_j); сверка с независимой ручной реализацией той же схемы.
        rng = np.random.default_rng(data_seed)
        gs = [rng.standard_normal(6) for _ in range(n_tasks)]
        out = pcgrad_project(gs, seed=0)
        ref = _pcgrad_paper_reference(gs, seed=0)
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)


def _pcgrad_paper_reference(gs, seed):
    """
    Ручная эталонная реализация оригинального PCGrad (Yu et al., 2020,
    Alg. 1): для каждого i остальные задачи перебираются в случайном
    порядке (np.random.default_rng(seed)); текущий g_i проецируется против
    ИСХОДНЫХ g_j (не против уже спроецированных); в конце — среднее.
    """
    rng = np.random.default_rng(seed)
    originals = [np.asarray(g, dtype=np.float64).reshape(-1) for g in gs]
    projected = [g.copy() for g in originals]
    n = len(originals)
    for i in range(n):
        for j in rng.permutation(n):
            if j == i:
                continue
            dot = float(projected[i] @ originals[j])
            if dot < 0.0:
                norm_sq = float(originals[j] @ originals[j])
                if norm_sq > 0.0:
                    projected[i] = projected[i] - (dot / norm_sq) * originals[j]
    return np.mean(projected, axis=0)


def _cagrad_dual_reference(gs, c):
    """
    Эталон CAGrad по двойственной задаче статьи (Liu et al., 2021, ур. 4–5):
    w* = argmin_{w ∈ симплекс} <g_w, g0> + sqrt(φ)·||g_w||, φ = c²||g0||²,
    d = g0 + sqrt(φ)·g_w*/||g_w*||. Другой алгоритм, чем в коде (там —
    прямая задача max t при <g_i, d> >= t).
    """
    from scipy import optimize

    G = np.stack(gs, axis=0)
    g0 = G.mean(axis=0)
    root_phi = c * np.linalg.norm(g0)

    def f(w):
        gw = w @ G
        return float(gw @ g0 + root_phi * np.linalg.norm(gw))

    n = G.shape[0]
    res = optimize.minimize(
        f,
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    gw = res.x @ G
    return g0 + root_phi * gw / np.linalg.norm(gw)


class TestCAGrad:
    def test_exact_solution_two_gradients(self):
        # g1=(1,0.5), g2=(-1,0.5): g0=(0,0.5). По Liu et al. (max_d min_i)
        # d* = (0, 0.5(1+c)): худшая задача убывает быстрее, чем при g0.
        # Прежний эталон (0, 0.5(1-c)) был решением min-max и закреплял
        # инвертированную постановку (В5 ревью).
        g1 = np.array([1.0, 0.5])
        g2 = np.array([-1.0, 0.5])
        for c in (0.0, 0.3, 0.6):
            d = cagrad_project({"a": g1, "b": g2}, c=c)
            assert np.allclose(d, [0.0, 0.5 * (1.0 + c)], atol=1e-6)

    def test_c_controls_minimal_progress(self):
        rng = np.random.default_rng(11)
        for c in (0.1, 0.5, 0.9):
            for _ in range(20):
                gs = [rng.standard_normal(4) for _ in range(3)]
                g0 = np.mean(gs, axis=0)
                d = cagrad_project(gs, c=c)
                # допустимость: шар вокруг g0
                assert np.linalg.norm(d - g0) <= c * np.linalg.norm(g0) + 1e-6
                # главное свойство CAGrad: худшая задача убывает не медленнее,
                # чем при простом усреднении
                worst_d = min(float(g @ d) for g in gs)
                worst_g0 = min(float(g @ g0) for g in gs)
                assert worst_d >= worst_g0 - 1e-7

    def test_matches_dual_formulation(self):
        rng = np.random.default_rng(12)
        for c in (0.2, 0.5, 0.8):
            for _ in range(10):
                gs = [rng.standard_normal(5) for _ in range(3)]
                d = cagrad_project(gs, c=c)
                ref = _cagrad_dual_reference(gs, c)
                worst = min(float(g @ d) for g in gs)
                worst_ref = min(float(g @ ref) for g in gs)
                # одинаковое значение задачи; при единственном решении — и d
                assert worst == pytest.approx(worst_ref, rel=1e-5, abs=1e-7)
                np.testing.assert_allclose(d, ref, rtol=1e-4, atol=1e-5)

    def test_zero_mean_returns_zero(self):
        out = cagrad_project([np.array([1.0, 0.0]), np.array([-1.0, 0.0])], c=0.5)
        assert np.allclose(out, [0.0, 0.0], atol=1e-12)

    def test_c_validation(self):
        with pytest.raises(ValueError, match="c"):
            cagrad_project([np.ones(2)], c=1.5)


# ---------------------------------------------------------------------------
# Стратегии весов
# ---------------------------------------------------------------------------


class TestWeightStrategies:
    def test_fixed_weights_constant(self):
        s = FixedWeights({"a": 1.0, "b": 2.0})
        w0 = s.initial_weights(["a", "b"])
        w1 = s.update({"a": 5.0, "b": 0.1}, None, 0)
        assert np.allclose(w0, [1.0, 2.0])
        assert np.allclose(w1, [1.0, 2.0])

    def test_fixed_weights_scalar_and_vector(self):
        assert np.allclose(FixedWeights(3.0).initial_weights(["a", "b"]), [3.0, 3.0])
        assert np.allclose(
            FixedWeights([1.0, 4.0]).initial_weights(["a", "b"]), [1.0, 4.0]
        )

    def test_uncertainty_reacts_to_loss_noise(self):
        s = UncertaintyWeighting()
        s.initial_weights(["noisy", "clean"])
        w = s.update({"noisy": 100.0, "clean": 1.0}, None, 0)
        assert w[0] < w[1]  # шумной компоненте — меньший вес
        assert np.mean(w) == pytest.approx(1.0)  # mean-нормировка
        # реакция на смену шума: веса меняются местами
        w2 = s.update({"noisy": 1.0, "clean": 100.0}, None, 1)
        assert w2[0] > w2[1]

    def test_self_adaptive_exponent_one(self):
        s = SelfAdaptiveWeights()
        s.initial_weights(["hi", "lo"])
        w = s.update({"hi": 100.0, "lo": 1.0}, None, 0)
        # w ∝ 1/loss: отношение ~ 100 (клип не срабатывает при eps)
        assert w[1] / w[0] == pytest.approx(100.0, rel=1e-3)

    def test_gradnorm_equalizes_weighted_norms(self):
        s = GradNormWeights()
        s.initial_weights(["big", "small"])
        grads = {"big": np.array([10.0, 0.0]), "small": np.array([1.0, 0.0])}
        w = s.update({"big": 1.0, "small": 1.0}, grads, 0)
        weighted = np.array([10.0 * w[0], 1.0 * w[1]])
        assert weighted[0] == pytest.approx(weighted[1], rel=1e-6)

    def test_gradnorm_keeps_weights_without_grads(self):
        s = GradNormWeights()
        w0 = s.initial_weights(["a", "b"])
        w1 = s.update({"a": 1.0, "b": 2.0}, None, 0)
        assert np.allclose(w0, w1)

    def test_gradnorm_requires_losses_keys(self):
        s = GradNormWeights()
        s.initial_weights(["a", "b"])
        with pytest.raises(KeyError, match="missing"):
            s.update({"a": 1.0}, {"a": np.ones(2)}, 0)

    @pytest.mark.parametrize(
        "strategy",
        [
            FixedWeights(1.0),
            UncertaintyWeighting(),
            SelfAdaptiveWeights(),
            GradNormWeights(),
        ],
    )
    def test_state_dict_roundtrip(self, strategy):
        names = ["a", "b"]
        strategy.initial_weights(names)
        grads = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 2.0])}
        strategy.update({"a": 3.0, "b": 0.7}, grads, 0)
        state = strategy.state_dict()
        state_json = json.dumps(state)  # JSON-сериализуемо
        clone = (
            FixedWeights(1.0)
            if isinstance(strategy, FixedWeights)
            else type(strategy)()
        )
        clone.load_state_dict(json.loads(state_json))
        assert np.allclose(clone._current(), strategy._current())
        assert clone.state_dict()["step"] == strategy.state_dict()["step"]

    def test_state_dict_type_mismatch(self):
        s = UncertaintyWeighting()
        with pytest.raises(ValueError, match="type"):
            s.load_state_dict({"type": "GradNormWeights"})

    def test_update_before_initial(self):
        s = FixedWeights(1.0)
        with pytest.raises(RuntimeError, match="initial_weights"):
            s.update({"a": 1.0}, None, 0)


# ---------------------------------------------------------------------------
# balanced_gradient
# ---------------------------------------------------------------------------


class TestBalancedGradient:
    def test_losses_match_evaluate_components(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        losses, grad = balanced_gradient(problem, phi, {"obs": 1.0})
        eval_result = problem.evaluate(phi)
        assert losses.keys() == eval_result.components.keys()
        for name, value in losses.items():
            assert value == pytest.approx(eval_result.components[name], rel=1e-10)
        assert grad.shape == (problem.size,)

    def test_stop_gradient_diagnostic_component(self, l0_factory):
        """Диагностическая stop_gradient-компонента не ломает градиент.

        Регрессия по полевому отчёту: balanced_gradient с компонентой,
        обёрнутой в tf.stop_gradient, на малых сетях даёт градиент,
        совпадающий с value_and_gradient; сегфолт из отчёта —
        масштабо-зависимый эффект больших графов (см. docs/troubleshooting.md).
        """

        class WithDiag:
            def __init__(self, inner):
                self._inner = inner

            def __call__(self, output, model):
                return self._inner(output, model)

            def components(self, output, model):
                comps = self._inner.components(output, model)
                comps["diag"] = tf.stop_gradient(
                    tf.reduce_mean(output.firing_rates["exc"])
                )
                return comps

            def residual(self, output):
                return self._inner.residual(output)

        base = _build_f64(l0_factory)
        problem = CalibrationProblem(
            base.network,
            base.parameter_space,
            base.t_sequence,
            inputs=base.inputs,
            objective=WithDiag(base.objective),
        )
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        losses, grad = balanced_gradient(problem, phi, {"obs": 1.0, "diag": 0.0})
        assert "diag" in losses
        _, grad_ref = base.value_and_gradient(phi)
        np.testing.assert_allclose(
            np.asarray(grad), np.asarray(grad_ref), rtol=1e-10, atol=1e-12
        )

    def test_weighted_sum_against_value_and_gradient(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        losses, grad = balanced_gradient(problem, phi, {"early": 2.0, "late": 1.0})
        # эталон: 2*g_early + g_late через отдельные value_and_gradient view
        pieces = []
        for name, w in (("early", 2.0), ("late", 1.0)):
            single = problem.objective.observations[0 if name == "early" else 1]
            view = problem.with_objective(ResidualLoss([single]))
            _, g = view.value_and_gradient(phi)
            pieces.append(w * np.asarray(g, dtype=np.float64))
        expected = pieces[0] + pieces[1]
        assert np.allclose(grad, expected, atol=1e-8)
        assert losses["early"] > 0.0 and losses["late"] > 0.0

    def test_projector_single_component_identity(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        _, grad_plain = balanced_gradient(problem, phi, {"obs": 1.0})
        _, grad_pc = balanced_gradient(
            problem, phi, {"obs": 1.0}, projector=pcgrad_project
        )
        assert np.allclose(grad_plain, grad_pc, atol=1e-12)

    def test_projector_kwargs_forwarded(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        calls = []

        def spy(grads, **kwargs):
            calls.append(dict(kwargs))
            return pcgrad_project(grads, **kwargs)

        balanced_gradient(
            problem,
            phi,
            {"obs": 1.0},
            projector=spy,
            projector_kwargs={"seed": 2},
        )
        assert calls == [{"seed": 2}]

    def test_pcgrad_kwargs_reproducible(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        _, g1 = balanced_gradient(
            problem,
            phi,
            {"early": 1.0, "late": 1.0},
            projector=pcgrad_project,
            projector_kwargs={"seed": 1},
        )
        _, g2 = balanced_gradient(
            problem,
            phi,
            {"early": 1.0, "late": 1.0},
            projector=pcgrad_project,
            projector_kwargs={"seed": 1},
        )
        np.testing.assert_allclose(g1, g2, rtol=1e-14, atol=1e-14)

    def test_projector_kwargs_validated(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi = np.asarray(problem.pack(), dtype=np.float64)
        with pytest.raises(TypeError, match="projector_kwargs"):
            balanced_gradient(
                problem,
                phi,
                {"obs": 1.0},
                projector=pcgrad_project,
                projector_kwargs={"seed"},  # set, не Mapping
            )
        with pytest.raises(ValueError, match="projector_kwargs"):
            balanced_gradient(problem, phi, {"obs": 1.0}, projector_kwargs={"seed": 1})

    def test_counters_incremented(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        nf0, ng0 = problem.n_forward, problem.n_gradient
        balanced_gradient(problem, phi, {"obs": 1.0})
        assert problem.n_forward == nf0 + 1
        assert problem.n_gradient == ng0 + 1

    def test_adjoint_problem_rejected(self):
        class FakeAdjoint:
            grad_method = "adjoint"

        with pytest.raises(NotImplementedError, match="adjoint"):
            balanced_gradient(FakeAdjoint(), np.zeros(1), {"a": 1.0})

    def test_adjoint_projector_rejected(self):
        class FakeAdjoint:
            grad_method = "adjoint"

        with pytest.raises(NotImplementedError, match="PCGrad"):
            balanced_gradient(
                FakeAdjoint(), np.zeros(1), {"a": 1.0}, projector=pcgrad_project
            )

    def test_trainer_rejected(self):
        class FakeTrainer:
            __module__ = "neuraltide.training.trainer"
            grad_method = "bptt"

        with pytest.raises(NotImplementedError, match="CalibrationProblem"):
            balanced_gradient(FakeTrainer(), np.zeros(1), {"a": 1.0})

    def test_non_component_objective_rejected(self, l0_factory):
        problem = _build_f64(l0_factory)
        problem = problem.with_objective(lambda predictions, network: tf.constant(0.0))
        phi = np.asarray(problem.pack(), dtype=np.float64)
        with pytest.raises(TypeError, match="components"):
            balanced_gradient(problem, phi, {"a": 1.0})

    def test_memory_guard_warns_on_many_components_long_scan(self, l0_factory):
        """Guard памяти: n>=4 и n*T*B >= 5000 — ровно один UserWarning."""
        problem = _many_component_problem(_build_f64(l0_factory), 1000, 5)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        weights = {f"obs{i}": 1.0 for i in range(5)}
        with pytest.warns(UserWarning, match="риск большого расхода памяти") as record:
            losses, grad = balanced_gradient(problem, phi, weights)
        assert len(record) == 1  # один раз на вызов
        assert set(losses) == set(weights)
        assert grad.shape == (problem.size,)

    def test_memory_guard_warns_before_first_backward(self, l0_factory, monkeypatch):
        problem = _many_component_problem(_build_f64(l0_factory), 1000, 5)
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        weights = {f"obs{i}": 1.0 for i in range(5)}

        def fail_first_backward(*args):
            raise RuntimeError("first backward failed")

        monkeypatch.setattr(robust_module, "_chain_gradient", fail_first_backward)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="first backward failed"):
                balanced_gradient(problem, phi, weights)
        memory_warnings = [
            item
            for item in caught
            if "риск большого расхода памяти" in str(item.message)
        ]
        assert len(memory_warnings) == 1

    def test_memory_guard_quiet_below_threshold(self, l0_factory):
        """Ниже порога по T (при n>=4) и по n (при T=1000) — тихо."""
        base = _build_f64(l0_factory)
        small_t = _many_component_problem(base, 60, 5)
        phi_s = np.asarray(small_t.pack(), dtype=np.float64) + 0.05
        few_components = _many_component_problem(base, 1000, 2)
        phi_f = np.asarray(few_components.pack(), dtype=np.float64) + 0.05
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            balanced_gradient(small_t, phi_s, {f"obs{i}": 1.0 for i in range(5)})
            balanced_gradient(few_components, phi_f, {"obs0": 1.0, "obs1": 1.0})
        assert not [
            w for w in caught if "риск большого расхода памяти" in str(w.message)
        ]

    def test_memory_guard_warns_on_rank2_time_sequence(self, l0_factory):
        """Guard ловит полевой формат t_sequence [B, T] (ранг 2): B=5, T=1000."""
        problem = _many_component_problem(
            _build_f64(l0_factory), 1000, 5, batch=5, time_rank3=False
        )
        assert problem.t_sequence.shape.rank == 2
        phi = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        weights = {f"obs{i}": 1.0 for i in range(5)}
        with pytest.warns(UserWarning, match="риск большого расхода памяти") as record:
            losses, grad = balanced_gradient(problem, phi, weights)
        assert len(record) == 1  # один раз на вызов
        assert set(losses) == set(weights)
        assert grad.shape == (problem.size,)


# ---------------------------------------------------------------------------
# Adaptive window sampler
# ---------------------------------------------------------------------------


class TestAdaptiveWindow:
    def _spiked_problem(self, problem: CalibrationProblem, s: int, e: int):
        """Target = rates(φ*) с трёхкратным выбросом в окне [s, e)."""
        phi = np.asarray(problem.pack(), dtype=np.float64)
        rates = np.asarray(problem.simulate(phi).firing_rates["exc"], dtype=np.float64)
        target = rates.copy()
        target[0, s:e, :] = 3.0 * rates[0, s:e, :]
        loss = ResidualLoss(
            [ObservationSpec(name="obs", population="exc", target=target)]
        )
        return problem.with_objective(loss), phi

    def test_selects_window_with_large_residual(self, l0_factory):
        problem = _build_f64(l0_factory)
        s, e = 30, 45
        p2, phi = self._spiked_problem(problem, s, e)
        sampler = adaptive_window_sampler(p2, window_size=15)
        start, stop = sampler.select(phi)
        assert (start, stop) == (s, e)
        energies = sampler.last_energies
        assert np.argmax(energies) == 2  # окна [0,15), [15,30), [30,45), ...
        assert energies[2] > 0.0
        assert np.sum(energies[:2]) == pytest.approx(0.0, abs=1e-12)

    def test_focused_view_boosts_selected_window_only(self, l0_factory):
        problem = _build_f64(l0_factory)
        s, e = 20, 35
        p2, phi = self._spiked_problem(problem, s, e)
        sampler = adaptive_window_sampler(p2, window_size=15, boost=4.0)
        focused = sampler(phi)
        new_spec = focused.objective.observations[0]
        m = np.asarray(new_spec.mask)
        assert float(m[0, s, 0]) == pytest.approx(4.0)
        assert float(m[0, 0, 0]) == pytest.approx(1.0)
        # исходная спецификация не мутирована
        assert p2.objective.observations[0].mask is None
        # focused loss больше plain (окно с ошибкой перевешено)
        output = p2.simulate(phi)
        assert float(focused.objective(output, None)) > float(
            p2.objective(output, None)
        )

    def test_sampler_does_not_mutate_original_specs(self, l0_factory):
        problem = _build_f64(l0_factory)
        p2, phi = self._spiked_problem(problem, 15, 30)
        sampler = adaptive_window_sampler(p2, window_size=15, boost=2.0)
        sampler(phi)
        assert p2.objective.observations[0].mask is None
        assert sampler.last_window == (15, 30)

    def test_multiplier_shape_and_bounds(self, l0_factory):
        problem = _build_f64(l0_factory)
        sampler = AdaptiveWindowFocus(problem, window_size=10, boost=2.5)
        mult = sampler.window_multiplier(10, 20)
        assert mult.shape == (1, int(problem.t_sequence.shape[1]), 1)
        assert float(mult[0, 10, 0]) == pytest.approx(2.5)
        assert float(mult[0, 19, 0]) == pytest.approx(2.5)
        assert float(mult[0, 20, 0]) == pytest.approx(1.0)

    def test_validation(self, l0_factory):
        problem = _build_f64(l0_factory)
        with pytest.raises(ValueError, match="focus"):
            adaptive_window_sampler(problem, window_size=10, focus="nope")
        with pytest.raises(ValueError, match="window_size"):
            adaptive_window_sampler(problem, window_size=0)
        with pytest.raises(ValueError, match="boost"):
            adaptive_window_sampler(problem, window_size=10, boost=0.5)
        plain = problem.with_objective(lambda predictions, network: tf.constant(0.0))
        with pytest.raises(TypeError, match="observations"):
            adaptive_window_sampler(plain, window_size=10)


# ---------------------------------------------------------------------------
# balanced_train
# ---------------------------------------------------------------------------


class TestBalancedTrain:
    def test_converges_and_logs_weights(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        eval0 = problem.evaluate(phi0)
        result = balanced_train(
            problem,
            phi0,
            UncertaintyWeighting(),
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
            max_steps=30,
            seed=123,
        )
        assert result.base.loss_best < 0.1 * (
            eval0.components["early"] + eval0.components["late"]
        )
        assert len(result.weight_history) == 30
        entry = result.weight_history[-1]
        assert {
            "step",
            "loss",
            "grad_norm",
            "w:early",
            "w:late",
            "l:early",
            "l:late",
        } <= set(entry)
        # веса неотрицательны и логируются на каждом шаге
        for h in result.weight_history:
            assert h["w:early"] > 0.0 and h["w:late"] > 0.0

    def test_memory_guard_warns_once_for_main_and_baseline(self, l0_factory):
        problem = _many_component_problem(_build_f64(l0_factory), 1000, 5)
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.05
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            balanced_train(
                problem,
                phi0,
                FixedWeights(1.0),
                optimizer="sgd",
                max_steps=2,
            )
        memory_warnings = [
            item
            for item in caught
            if "риск большого расхода памяти" in str(item.message)
        ]
        assert len(memory_warnings) == 1

    def test_baseline_recorded_in_notes_and_dict(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        result = balanced_train(
            problem, phi0, FixedWeights(1.0), optimizer="sgd", max_steps=5
        )
        assert result.baseline["method"] == "FixedWeights(1.0)"
        assert "baseline" in result.notes.lower()
        assert "FixedWeights(1.0)" in result.notes
        assert result.baseline["history_len"] == 5
        assert result.baseline["best_loss"] > 0.0

    def test_with_pcgrad_projector(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        result = balanced_train(
            problem,
            phi0,
            FixedWeights(1.0),
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
            max_steps=10,
            projector=pcgrad_project,
        )
        assert "PCGrad" in result.notes
        assert len(result.weight_history) == 10

    def test_projector_kwargs_same_in_main_and_baseline(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        calls = []

        def spy(grads, **kwargs):
            calls.append(dict(kwargs))
            return pcgrad_project(grads, **kwargs)

        result = balanced_train(
            problem,
            phi0,
            FixedWeights(1.0),
            optimizer="sgd",
            max_steps=3,
            projector=spy,
            projector_kwargs={"seed": 1},
        )
        # основной прогон (3 шага) + baseline (3 шага) — одинаковые kwargs
        assert calls == [{"seed": 1}] * 6
        # kwargs сохранены в config и упомянуты в notes; сериализация валидна
        assert result.base.config["projector_kwargs"] == {"seed": 1}
        assert "seed" in result.notes
        json.dumps(result.to_dict())

    def test_pcgrad_seeded_train_reproducible(self, l0_factory):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        kwargs = {
            "optimizer": "sgd",
            "max_steps": 3,
            "projector": pcgrad_project,
            "projector_kwargs": {"seed": 7},
        }
        first = balanced_train(problem, phi0, FixedWeights(1.0), **kwargs)
        second = balanced_train(problem, phi0, FixedWeights(1.0), **kwargs)
        assert first.weight_history == second.weight_history
        assert np.allclose(first.base.phi_best, second.base.phi_best, atol=1e-15)
        assert first.baseline["best_loss"] == second.baseline["best_loss"]

    def test_history_path_written(self, l0_factory, tmp_path):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        path = os.path.join(tmp_path, "history.json")
        balanced_train(
            problem,
            phi0,
            FixedWeights(1.0),
            optimizer="sgd",
            max_steps=4,
            history_path=path,
        )
        with open(path) as f:
            hist = json.load(f)
        assert len(hist) == 4
        assert hist[0]["step"] == 0

    def test_serialization_roundtrip(self, l0_factory, tmp_path):
        problem = _two_component_problem(_build_f64(l0_factory))
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        result = balanced_train(
            problem, phi0, UncertaintyWeighting(), optimizer="sgd", max_steps=4
        )
        path = os.path.join(tmp_path, "result.json")
        result.save(path)
        loaded = BalancedResult.load(path)
        assert loaded.base.loss_best == pytest.approx(result.base.loss_best)
        assert loaded.weight_history == result.weight_history
        assert loaded.notes == result.notes
        assert loaded.baseline == result.baseline
        assert np.allclose(loaded.base.phi_best, result.base.phi_best)
        # to_dict JSON-сериализуем
        json.dumps(result.to_dict())

    def test_validations(self, l0_factory):
        problem = _build_f64(l0_factory)
        phi0 = np.asarray(problem.pack(), dtype=np.float64)
        with pytest.raises(ValueError, match="max_steps"):
            balanced_train(problem, phi0, FixedWeights(1.0), max_steps=0)
        with pytest.raises(ValueError, match="optimizer"):
            balanced_train(
                problem, phi0, FixedWeights(1.0), max_steps=2, optimizer="nope"
            )
        with pytest.raises(TypeError, match="WeightStrategy"):
            balanced_train(problem, phi0, object(), max_steps=2)
        plain = problem.with_objective(lambda predictions, network: tf.constant(0.0))
        with pytest.raises(TypeError, match="components"):
            balanced_train(plain, phi0, FixedWeights(1.0), max_steps=2)

    def test_adjoint_rejected(self, l0_factory):
        class FakeAdjoint:
            grad_method = "adjoint"

        with pytest.raises(NotImplementedError, match="adjoint"):
            balanced_train(FakeAdjoint(), np.zeros(1), FixedWeights(1.0), max_steps=2)
