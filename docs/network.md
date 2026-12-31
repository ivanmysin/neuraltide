# Сеть (NetworkGraph и NetworkRNN)

NeuralTide предоставляет два основных класса для построения и симуляции нейронных сетей:

- **NetworkGraph** — описание топологии сети
- **NetworkRNN** — симуляция сети на временной оси

---

## NetworkGraph

**Файл**: `neuraltide/core/network.py`

Класс для описания топологии сети: популяции и синаптические проекции.

### Концепция

NetworkGraph хранит:
- Все динамические популяции
- Все объявленные внешние входы (через `declare_input`)
- Все синаптические проекции
- Проверку корректности топологии

### Конструктор

```python
NetworkGraph(dt: float)
```

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `dt` | float | Шаг интегрирования в мс |

### Методы

#### `add_population(name, model)`

Регистрирует динамическую популяцию.

```python
graph.add_population("exc", pop)
```

**Raises**: `ValueError` если имя уже занято.

#### `declare_input(name, n_units)`

Объявляет внешний входной источник. В отличие от старого `add_input_population`, это не создаёт объект PopulationModel — входные частоты передаются извне через `pack_inputs()` и `inputs=` в `call()`.

```python
graph.declare_input("input", n_units=gen.n_units)
```

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `name` | str | Уникальное имя входа (используется как `src` в `add_synapse`) |
| `n_units` | int | Число входных каналов (должно совпадать с `generator.n_units`) |

**Raises**:
- `ValueError` если имя уже занято
- `ValueError` если имя конфликтует с именем популяции

#### `pack_inputs(input_dict)`

Складывает именованные входные тензоры в один тензор для передачи в `NetworkRNN.call()`.

```python
inputs = graph.pack_inputs({"input": gen(t_seq)})
```

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `input_dict` | Dict[str, Tensor] | Словарь `{name: tensor[batch, T, n_units_i]}` |

**Возвращает**: `tf.Tensor` shape `[batch, T, total_input_units]`

Тензоры упаковываются в порядке объявления входов через `declare_input()`.

#### `add_synapse(name, model, src, tgt)`

Регистрирует синаптическую проекцию.

```python
graph.add_synapse("input->exc", syn, src="input", tgt="exc")
```

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `name` | str | Уникальное имя синапса |
| `model` | SynapseModel | Экземпляр синапса |
| `src` | str | Имя исходной популяции или объявленного входа |
| `tgt` | str | Имя целевой популяции |

**Raises**:
- `ValueError` если имя уже занято
- `ValueError` если src или tgt не зарегистрированы
- `ValueError` если `n_pre` синапса не совпадает с `n_units` источника

#### `validate()`

Проверяет корректность топологии перед построением NetworkRNN.

Проверки:
1. `n_pre` каждого синапса == `n_units` исходной популяции/входа
2. `n_post` каждого синапса == `n_units` целевой популяции
3. Все динамические популяции имеют хотя бы один входящий синапс

```python
graph.validate()  # Raises ValueError при ошибке
```

### Свойства

#### `population_names`

Список имён всех динамических популяций.

```python
graph.population_names  # ['exc', 'inh']
```

#### `synapse_names`

Список всех имён синапсов.

```python
graph.synapse_names  # ['input->exc', 'exc->inh', 'inh->exc']
```

#### `dynamic_population_names`

Список имён динамических популяций.

```python
graph.dynamic_population_names  # ['exc', 'inh']
```

#### `input_names`

Список имён объявленных внешних входов (в порядке объявления).

```python
graph.input_names  # ['theta', 'place']
```

#### `input_offsets`

Словарь `{name: offset}` — смещение каждого входа в стекированном тензоре.

```python
graph.input_offsets  # {'theta': 0, 'place': 1}
```

#### `total_input_units`

Общее число входных каналов.

```python
graph.total_input_units  # 3
```

### Пример полного графа

```python
import numpy as np
import tensorflow as tf
from neuraltide.core.network import NetworkGraph
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import TsodyksMarkramSynapse, StaticSynapse
from neuraltide.inputs import VonMisesGenerator
from neuraltide.integrators import RK4Integrator

dt = 0.05

# Генератор тета-ритма
gen = VonMisesGenerator(
    dt=dt,
    params={
        "mean_rate": 20.0,
        "R": 0.5,
        "freq": 8.0,
        "phase": 0.0,
    },
    name="theta_gen",
)

# Возбуждающая популяция
pop_exc = IzhikevichMeanField(
    dt=dt,
    params={
        "tau_pop": {"value": [1.0, 1.0], "trainable": False},
        "alpha": {"value": [0.5, 0.5], "trainable": False},
        "a": {"value": [0.02, 0.02], "trainable": False},
        "b": {"value": [0.2, 0.2], "trainable": False},
        "w_jump": {"value": [0.1, 0.1], "trainable": False},
        "Delta_I": {"value": [0.5, 0.6], "trainable": True, "min": 0.01, "max": 2.0},
        "I_ext": {"value": [0.1, 0.2], "trainable": True, "min": -2.0, "max": 2.0},
    },
)

# Входной синапс (Tsodyks-Markram)
syn_in = TsodyksMarkramSynapse(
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

# Рекуррентный синапс
syn_rec = TsodyksMarkramSynapse(
    n_pre=2,
    n_post=2,
    dt=dt,
    params={
        "gsyn_max": {"value": 0.05, "trainable": True},
        "tau_f": {"value": 20.0, "trainable": True, "min": 6.0, "max": 240.0},
        "tau_d": {"value": 5.0, "trainable": True, "min": 2.0, "max": 15.0},
        "tau_r": {"value": 200.0, "trainable": True, "min": 91.0, "max": 1300.0},
        "Uinc": {"value": 0.2, "trainable": True, "min": 0.04, "max": 0.7},
        "pconn": {"value": [[1, 1], [1, 1]], "trainable": False},
        "e_r": {"value": 0.0, "trainable": False},
    },
)

# Построение графа
graph = NetworkGraph(dt=dt)
graph.declare_input("theta", n_units=gen.n_units)
graph.add_population("exc", pop_exc)
graph.add_synapse("theta->exc", syn_in, src="theta", tgt="exc")
graph.add_synapse("exc->exc", syn_rec, src="exc", tgt="exc")

# Валидация
graph.validate()

# Подготовка входных данных
t_values = np.arange(0, 1000, dt, dtype=np.float32)
t_seq = tf.constant(t_values[None, :, None])
inputs = graph.pack_inputs({"theta": gen(t_seq)})
```

---

## NetworkRNN

**Файл**: `neuraltide/core/network.py`

Слой Keras для симуляции сети на временно́й оси.

### Концепция

NetworkRNN использует `tf.while_loop` и TensorArray для пошагового
интегрирования сети. В split-режиме сначала обновляются синапсы, затем
популяции получают токи по новым состояниям синапсов. В network-режиме
интегратор получает согласованную правую часть всей сети по состояниям на
начало шага.

### Конструктор

```python
NetworkRNN(
    graph: NetworkGraph,
    integrator: BaseIntegrator,
    stability_penalty_weight: float = 0.0,
    *,
    integration_mode: str = "split",
    jit_compile: bool = False,
    **kwargs
)
```

| Параметр | Тип | Описание | По умолчанию |
|----------|-----|---------|--------------|
| `graph` | NetworkGraph | Граф сети | — |
| `integrator` | BaseIntegrator | Интегратор | — |
| `stability_penalty_weight` | float | Вес штрафа за стабильность | 0.0 |
| `integration_mode` | str | Режим интегрирования: `'split'` или `'network'` | `'split'` |
| `jit_compile` | bool | XLA-компиляция скана через `tf.function(jit_compile=True)` | `False` |

### Режим интегрирования (integration_mode)

- `'split'` (по умолчанию): на каждом шаге сначала обновляются синапсы,
  затем популяции — с токами по новым состояниям синапсов. Из-за
  расщепления порядок на связанной сети не выше 2 (подробности и числа —
  `docs/integrators.md`).
- `'network'`: интегратор делает один согласованный шаг по всей связанной
  сети (`step_network` поверх `_JointNetworkRHS`); RK4 сохраняет порядок ~4
  на связанной сети. Требует `integrator.supports_network_step=True`
  (Euler/Heun/RK4/Rosenbrock; AdaptiveRK/IMEX/Exponential бросят
  `ValueError`). Ограничения режима: `stability_loss` равен 0 (не
  оценивается); градиенты (BPTT / discrete adjoint) поддержаны.

Режим задаётся один раз в конструкторе и един на весь прогон. Форматы
`final_state` и `initial_state` (плоские списки `(pop_states, syn_states)`)
от режима не зависят, поэтому carry-цепочки продолжения симуляции
(`output.final_state` → `initial_state` следующего прогона) работают в обоих
режимах.

### Вызов сети

```python
output = network(
    t_sequence,
    inputs=None,
    initial_state=None,
    training=None,
    chunk_length=None,
    chunk_grad="checkpointed",
    return_rates=True,
)
```

**Аргументы**:
- `t_sequence`: tf.Tensor shape `[batch, T, 1]` или `[batch, T]` — временная последовательность в мс
- `inputs`: Optional tf.Tensor shape `[batch, T, total_input_units]` — предвычисленные частоты разрядов внешних входов, упакованные через `graph.pack_inputs()`. Если граф не содержит объявленных входов — `None`
- `initial_state`: Optional[Tuple[pop_states, syn_states]] — плоские списки тензоров состояния популяций и синапсов с общей батч-осью B. Если None, используется `get_initial_state(batch_size=B)` со значениями по умолчанию конкретных моделей (они не обязаны быть нулевыми).
- `training`: игнорируется, сохранён для Keras-совместимости.
- `chunk_length`: `None` — целый прогон; положительный int — сегментированный прогон с carry и памятью градиента O(chunk_length).
- `chunk_grad`: `'checkpointed'` (точный BPTT) или `'truncated'` (stop_gradient между сегментами).
- `return_rates`: при `False` возвращается пустой `firing_rates`, а `final_state` сохраняется (predict-only).

**Возвращает**: `NetworkOutput`

### NetworkOutput

```python
class NetworkOutput(NamedTuple):
    firing_rates: Dict[str, TensorType]  # {pop_name: [batch, T, n_units]}
    stability_loss: TensorType  # скаляр
    final_state: Tuple[
        StateList, StateList
    ]  # конечное состояние для продолжения симуляции
```

### Свойства

#### `trainable_variables`

Агрегирует trainable_variables из всех популяций и синапсов графа.

```python
network.trainable_variables
# [<tf.Variable ...>, ...]
```

### Методы

#### `get_initial_state(batch_size=1)`

Возвращает начальное состояние сети.

```python
init_pop, init_syn = network.get_initial_state(batch_size=2)
```

**Возвращает**: `Tuple[StateList, StateList]`

---

## Симуляция

### Простейший пример

```python
import numpy as np
import tensorflow as tf

# ... создание графа ...

network = NetworkRNN(graph, integrator=RK4Integrator())

# Временная последовательность
T = 1000  # мс
dt = 0.5
t_values = np.arange(0, T, dt, dtype=np.float32)
t_seq = tf.constant(t_values[None, :, None])  # [1, T/dt, 1]

# Входные данные (если есть объявленные входы)
inputs = graph.pack_inputs({"input": gen(t_seq)})

# Запуск
output = network(t_seq, inputs=inputs)

# Результат
print(output.firing_rates["exc"].shape)  # [1, 2000, 2]
rates = output.firing_rates["exc"].numpy()
```

### Симуляция с пользовательским начальным состоянием

```python
# Получение начального состояния
init_pop, init_syn = network.get_initial_state()

# Модификация состояния
init_pop[0] = tf.constant([[0.5, 0.5]])  # r = 0.5
init_pop[1] = tf.constant([[0.1, 0.1]])  # v = 0.1

# Запуск с пользовательским состоянием
output = network(t_seq, inputs=inputs, initial_state=(init_pop, init_syn))
```

### Симуляция с позиционно-зависимым входом

PlaceFieldGenerator использует координаты `(x, y)`, которые передаются как входные данные через `pack_inputs()`. Опционально можно передать и скорости `(vx, vy)` (см/мс) — тогда фазовая прецессия использует проекцию на направление движения и различает заход в поле и выход из него.

```python
import numpy as np
import tensorflow as tf
from neuraltide.inputs import PlaceFieldGenerator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import StaticSynapse

# Создание генератора, работающего с пространственными координатами (см)
gen = PlaceFieldGenerator(
    dt=0.5,
    params={
        "center_x": [40.0, -50.0],
        "center_y": [30.0, 40.0],
        "radius": [35.0, 40.0],
        "peak_rate": [25.0, 30.0],
        "background_rate": [2.0, 3.0],
        "theta_modulation_factor": 0.0,
        "precession_slope": [30.0, 35.0],
        "precession_init_phase": [0.0, 90.0],
        "phase_outside": 0.0,
        "R": 0.6,
        "freq": 8.0,
    },
)

pop = IzhikevichMeanField(
    dt=0.5,
    params={
        "tau_pop": [1.0, 1.0],
        "alpha": [0.5, 0.5],
        "a": [0.02, 0.02],
        "b": [0.2, 0.2],
        "w_jump": [0.1, 0.1],
        "Delta_I": [0.05, 0.05],
        "I_ext": [0.0, 0.0],
    },
)
syn = StaticSynapse(
    n_pre=2,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max": [[1.0, 0.0], [0.0, 1.0]],
        "pconn": 1.0,
        "e_r": 5.0,
    },
)

graph = NetworkGraph(dt=0.5)
graph.declare_input("place", n_units=gen.n_units)
graph.add_population("readout", pop)
graph.add_synapse("place->readout", syn, src="place", tgt="readout")

network = NetworkRNN(graph, integrator=RK4Integrator())

# Время
T = 5000
t_values = np.arange(0, T, 0.5, dtype=np.float32)
t_seq = tf.constant(t_values[None, :, None])  # [1, T/dt, 1]

# Траектория: позиции (x, y) + скорости (vx, vy) в см и см/мс
n_steps = len(t_values)
r_traj = 70.0  # см
theta = 2.0 * np.pi * np.arange(n_steps) / n_steps * 2  # 2 оборота
pos_x = r_traj * np.cos(theta)
pos_y = r_traj * np.sin(theta)
dt = 0.5
vx = np.gradient(pos_x, dt)  # см/мс
vy = np.gradient(pos_y, dt)
extra = tf.constant(
    np.stack([pos_x, pos_y, vx, vy], axis=-1).astype(np.float32)[None, :, :]
)  # [1, T/dt, 4]

# Упаковка входов: PlaceFieldGenerator генерирует частоты с учётом координат
rates = gen(t_seq, extra_inputs=extra)
inputs = graph.pack_inputs({"place": rates})

# Запуск
output = network(t_seq, inputs=inputs)
print(output.firing_rates["readout"].shape)  # [1, T/0.5, 2]
```

### Мониторинг стабильности

```python
network = NetworkRNN(graph, integrator=RK4Integrator(), stability_penalty_weight=1e-3)

output = network(t_seq, inputs=inputs)

# Штраф за стабильность
print(output.stability_loss)  # скаляр
```

> **Примечание.** В режиме `integration_mode='network'` оценка
> стабильности не производится и `stability_loss` равен нулю
> (`step_network` не аккумулирует per-step `local_error`) — мониторинг
> стабильности работает в split-режиме (по умолчанию).

---

## Внутренняя структура (_step_fn)

Публичный `call` — eager-нормализация аргументов (ранги, `inputs=None`,
`initial_state=None`, согласование батч-осей), далее прогон идёт
через `self._scan_compiled` — `tf.function` с закреплённой
`input_signature` (T и B динамические; ядро строится в `_build()` и не
ретрейсится при смене T или B). Функция
`_step_fn` выполняет один шаг симуляции и трассируется внутри этого
графа (самостоятельных `@tf.function`-декораторов в модуле нет);
опция `jit_compile=True` компилирует скан через XLA (см.
`docs/optimization.md`, «Компилируемый режим»):

```python
def _step_fn(states, t, input_step, graph, integrator, *, integration_mode="split"):
    # 1. Распаковка состояний с использованием кэшированных оффсетов
    pop_states_dict = {...}
    syn_states_dict = {...}

    # integration_mode='network': единый шаг интегратора по всей сети —
    # integrator.step_network(_JointNetworkRHS(graph, input_rates),
    #                         pop_states, syn_states, graph.dt);
    # stability-аккумулятор возвращается неизменным.

    # 2. Вычисление синаптических токов с использованием кэша _syn_info_cache
    for syn_name, entry, _ in graph._syn_info_cache:
        pre_rate = src_pop.get_firing_rate(src_state)
        post_v = tgt_pop.observables(tgt_state)["v_mean"]
        new_syn_state, local_err = integrator.step_synapse(...)
        current_dict = compute_synapse_current(...)

        syn_I[tgt] += current_dict["I_syn"]
        syn_g[tgt] += current_dict["g_syn"]

    # 3. Интегрирование популяций с использованием кэша _pop_info_cache
    for name, pop, _ in graph._pop_info_cache:
        total_syn = {"I_syn": syn_I[name], "g_syn": syn_g[name]}
        new_pop_state, local_err = integrator.step(pop, pop_state, total_syn)

    return (new_pop_states, new_syn_states, stability_error)
```

Внешние входы (`input_step`) передаются на каждом шаге как срез упакованного
тензора `inputs`; внутри шага в обоих режимах они заморожены (zero-order
hold).

### Кэширование структур

NetworkGraph использует кэши для ускорения итераций:
- `_pop_info_cache`: список кортежей `(name, pop, state_size)` для всех популяций
- `_syn_info_cache`: список кортежей `(name, entry, state_size)` для всех синапсов
- `_dynamic_pop_indices`: индексы динамических популяций в кэше

Кэши автоматически строятся при вызове `validate()` и сбрасываются при добавлении новых популяций/синапсов.

---

## Ограничения

### Все динамические популяции должны иметь вход

```python
# Предупреждение (не ошибка)
graph.validate()
# UserWarning: Population 'exc' has no incoming synapses.
```

### Согласование n_units

```python
# Ошибка: n_pre != n_units источника
pop = IzhikevichMeanField(dt=0.5, params={...})  # n_units=4
syn = StaticSynapse(n_pre=2, n_post=4, ...)  # n_pre=2 != 4
graph.add_synapse('syn', syn, src='pop', tgt='pop2')
# ValueError: n_pre=2 != src 'pop' n_units=4
```
