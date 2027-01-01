# Обучение нейронных сетей

NeuralTide поддерживает два метода вычисления градиентов для обучения:

1. **BPTT** (Backpropagation Through Time) — стандартный метод через TensorFlow GradientTape
2. **Discrete adjoint** (дискретный метод сопряжённых состояний) — метод с низким потреблением памяти, дифференцирующий тот же split- или network-wide шаг, что и прямой прогон

По умолчанию используется BPTT. Для переключения на adjoint см. раздел [Метод сопряжённых состояний](#метод-сопряжённых-состояний).

---

## Trainer

Обучение сети выполняется через класс `Trainer`:

```python
from neuraltide.training import Trainer, CompositeLoss, MSELoss, StabilityPenalty

loss_fn = CompositeLoss(
    [
        (1.0, MSELoss(target)),
        (1e-3, StabilityPenalty()),
    ]
)
trainer = Trainer(network, loss_fn, optimizer=tf.keras.optimizers.Adam(1e-3))
history = trainer.fit(t_seq, inputs=inputs, epochs=epochs, verbose=1)
```

### Параметры Trainer

| Параметр | Тип | Описание |
|----------|-----|----------|
| `network` | NetworkRNN | Обучаемая сеть |
| `loss_fn` | BaseLoss | Функция потерь |
| `optimizer` | tf.optimizers | Оптимизатор TensorFlow |
| `grad_method` | str | Метод градиентов: `"bptt"` (по умолчанию) или `"adjoint"` |

### Методы Trainer

- `fit(t_seq, inputs=None, epochs=10, callbacks=None, verbose=1, initial_state=None)` — обучение сети; цели берутся из `loss_fn`
- `predict(t_seq, inputs, chunk_length=None, chunk_grad='checkpointed')` — предсказание без обучения
- `export_results(path, format="json")` — экспорт результатов в JSON или CSV

### Экспорт результатов

Результаты оптимизации можно экспортировать в JSON или CSV:

```python
# После обучения
history = trainer.fit(t_seq, inputs=inputs, epochs=100)

# Экспорт в JSON (по умолчанию)
trainer.export_results("results.json")

# Экспорт в CSV
trainer.export_results("results.csv", format="csv")

# Без конфигурации сети
trainer.export_results("results.json", include_config=False)
```

**JSON** — содержит:
- `trainable_variables` — список {name, value} для каждого обучаемого параметра
- `loss_history` — история loss по эпохам
- `config` — параметры всех популяций и синапсов

**CSV** — таблица с колонками name, value

---

## Функции потерь

### MSELoss

Среднеквадратичная ошибка между предсказанием и целью:

```python
from neuraltide.training import MSELoss

loss = MSELoss(target)
```

### StabilityPenalty

Возвращает `output.stability_loss` — взвешенную оценку локальной ошибки
интегрирования, накопленную в split-режиме. В network-режиме эта оценка
не вычисляется и равна нулю:

```python
from neuraltide.training import StabilityPenalty

loss = StabilityPenalty()
```

### CompositeLoss

Комбинация нескольких функций потерь с весами:

```python
from neuraltide.training import CompositeLoss, MSELoss, StabilityPenalty

loss_fn = CompositeLoss(
    [
        (1.0, MSELoss(target)),  # основная ошибка
        (1e-3, StabilityPenalty()),  # штраф за нестабильность
    ]
)
```

---

## Оптимизаторы

Используются стандартные оптимизаторы TensorFlow:

```python
optimizer = tf.keras.optimizers.Adam(1e-3)
optimizer = tf.keras.optimizers.SGD(1e-2, momentum=0.9)
optimizer = tf.keras.optimizers.RMSprop(1e-3)
```

---

## Колбэки

### DivergenceDetector

Останавливает обучение при расходимости:

```python
from neuraltide.training import DivergenceDetector

callbacks = [DivergenceDetector(threshold=1e6)]
trainer.fit(t_seq, inputs=inputs, epochs=500, callbacks=callbacks)
```

### GradientMonitor

Логирует нормы градиентов по переменным. Trainer пробрасывает градиенты в
колбэки через `logs["grads"]` на каждой эпохе (до клиппинга); монитор
сохраняет историю норм в `monitor.history` — список dict с ключами
`epoch`, `global_norm`, `norms`:

```python
from neuraltide.training import GradientMonitor

monitor = GradientMonitor(log_every=50)
callbacks = [monitor]
# После обучения: monitor.history — история норм градиентов по эпохам
```

### ExperimentLogger

Сохраняет историю обучения:

```python
from neuraltide.training import ExperimentLogger

callbacks = [ExperimentLogger(log_dir="./logs")]
```

---

## Метод сопряжённых состояний

Метод сопряжённых состояний (adjoint state method) вычисляет градиенты через отдельные локальные шаги backward pass и не хранит полный вычислительный граф BPTT для всех шагов.

### Зачем нужен adjoint?

BPTT хранит состояния и активации вычислительного графа на всех временных шагах для backpropagation. Это требует O(T) памяти, где T — число шагов.

Discrete adjoint тоже хранит стекированные состояния всех T шагов: память под состояния остаётся O(T). Экономия относится к локальным вычислительным графам и Python-объектам backward pass: их число и размер не растут с T (O(1) по T), а полный граф активаций BPTT не сохраняется.

### Когда использовать adjoint?

- **Длинные временные последовательности** (T > 500), когда основной расход приходится на активации графа BPTT
- **Ограниченная видеопамять** (GPU) с учётом того, что стек состояний O(T) всё равно хранится
- **Большие модели** с many parameters

### Потребление памяти и времени

Дискретный adjoint использует сохранённые стекированные состояния и строит
локальный `GradientTape` на каждом шаге backward pass. Память под состояния —
O(T), под локальные графы шага и Python-объекты — O(1) по T. Конкретные
затраты памяти и времени зависят от сети, интегратора, dtype и устройства;
измеряйте их на своей задаче через
[`example_compare_gradients.py`](../examples/example_compare_gradients.py).

### Использование adjoint

```python
from neuraltide.training import Trainer

trainer = Trainer(
    network, loss_fn, optimizer=tf.keras.optimizers.Adam(1e-3), grad_method="adjoint"
)

history = trainer.fit(t_seq, inputs=inputs, epochs=100)
```

### Сравнение градиентов

Для верификации можно сравнить градиенты adjoint и BPTT:

```python
from neuraltide.optimization import compare_bptt_adjoint

report = compare_bptt_adjoint(network, loss_fn, t_seq, inputs=inputs)

print(report["loss_abs_diff"])  # разница потерь BPTT vs adjoint
print(report["max_grad_abs_diff"])  # максимальная разница градиентов
print(report["cosine_similarity"])  # косинусная близость векторов градиентов
```

### Adjoint и режим интегрирования (integration_mode)

`AdjointSolver` захватывает `network.integration_mode` (по умолчанию
`'split'`) и проигрывает его во всех шагах backward-циклов, поэтому
**discrete adjoint** дифференцирует ровно тот шаг, который сделан в прямом
прогоне — включая network-wide шаг `step_network`
(`integration_mode='network'`). Adjoint и BPTT поддержаны в обоих режимах
интегрирования.

**Ограничение stability-штрафа**: `step_network` не возвращает per-step
`local_error`, поэтому в network-режиме `stability_loss` равен нулю и
`StabilityPenalty` не даёт ни сигнала, ни градиента — штрафы за
стабильность работают только в split-режиме.

---

## Пример: Полное обучение с adjoint

```python
import numpy as np
import tensorflow as tf
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import TsodyksMarkramSynapse
from neuraltide.inputs import VonMisesGenerator
from neuraltide.integrators import RK4Integrator
from neuraltide.training import Trainer, CompositeLoss, MSELoss, StabilityPenalty

dt = 0.05
T = 50
epochs = 200

# Создание сети
gen = VonMisesGenerator(
    dt=dt,
    params={
        "mean_rate": 20.0,
        "R": 0.5,
        "freq": 8.0,
        "phase": 0.0,
    },
)

pop = IzhikevichMeanField(
    dt=dt,
    params={
        "tau_pop": [1.0, 1.0],
        "alpha": [0.5, 0.5],
        "a": [0.02, 0.02],
        "b": [0.2, 0.2],
        "w_jump": [0.1, 0.1],
        "Delta_I": {"value": [0.5, 0.6], "trainable": True, "min": 0.01, "max": 2.0},
        "I_ext": {"value": [0.1, 0.2], "trainable": True, "min": -2.0, "max": 2.0},
    },
)

syn = TsodyksMarkramSynapse(
    n_pre=1,
    n_post=2,
    dt=dt,
    params={
        "gsyn_max": {"value": [[0.1, 0.1]], "trainable": True},
        "tau_f": {"value": 20.0, "trainable": True, "min": 6.0, "max": 240.0},
        "tau_d": {"value": 5.0, "trainable": True, "min": 2.0, "max": 15.0},
        "tau_r": {"value": 200.0, "trainable": True, "min": 91.0, "max": 1300.0},
        "Uinc": {"value": 0.2, "trainable": True, "min": 0.04, "max": 0.7},
        "pconn": {"value": [[1.0, 1.0]], "trainable": False},
        "e_r": {"value": 0.0, "trainable": False},
    },
)

graph = NetworkGraph(dt=dt)
graph.declare_input("theta", n_units=gen.n_units)
graph.add_population("exc", pop)
graph.add_synapse("theta->exc", syn, src="theta", tgt="exc")

network = NetworkRNN(graph, integrator=RK4Integrator(), stability_penalty_weight=1e-3)

# Целевые данные
t_values = np.arange(T, dtype=np.float32) * dt
target_0 = 10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0)
target_1 = 8.0 + 4.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0 + 0.5)
target = {"exc": tf.constant(np.stack([target_0, target_1], axis=-1)[None, :, :])}

t_seq = tf.constant(t_values[None, :, None])
inputs = graph.pack_inputs({"theta": gen(t_seq)})

# Обучение с adjoint
loss_fn = CompositeLoss(
    [
        (1.0, MSELoss(target)),
        (1e-3, StabilityPenalty()),
    ]
)
trainer = Trainer(
    network, loss_fn, optimizer=tf.keras.optimizers.Adam(1e-3), grad_method="adjoint"
)
history = trainer.fit(t_seq, inputs=inputs, epochs=epochs, verbose=50)

print(f"Initial loss: {history.loss_history[0]:.4f}")
print(f"Final loss: {history.loss_history[-1]:.4f}")
```

---

## Ограничения

1. **Adjoint работает только для моделей с дискретным временем** — непрерывные методы (CTNG) не поддерживаются
2. **Проверяйте согласие с BPTT на своей задаче** — `compare_bptt_adjoint` возвращает абсолютные разницы и cosine similarity; универсальной константы точности нет
3. **Adjoint несовместим с XLA и чанкингом** — `Trainer(jit_compile=True, grad_method='adjoint')` поднимает `NotImplementedError`, а `chunk_length` с adjoint — `ValueError`
4. **Stability-штрафы — только split-режим** — в network-режиме `stability_loss == 0` и `StabilityPenalty` не оценивается
