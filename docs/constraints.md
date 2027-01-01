# Ограничения параметров

NeuralTide ограничивает обучаемые параметры через Keras constraints. В публичном
API есть один класс ограничений — `MinMaxConstraint`; границы обычно задаются
непосредственно в словаре `params` модели.

## Границы в `params`

Каждый параметр принимает сырое значение или словарь с ключами `value`,
`trainable`, `min`, `max`:

```python
params = {
    "rate": {
        "value": 0.5,
        "trainable": True,
        "min": 0.0,
        "max": 1.0,
    }
}
```

- `min` и `max` необязательны и могут задаваться по отдельности;
- скалярная граница применяется ко всем элементам параметра, последовательность
  границ — поэлементно;
- ограничение создаётся только для `trainable=True`; у необучаемого параметра
  Keras constraint отсутствует;
- применение ограничения после шага оптимизатора выполняет `Trainer`. При ручном
  `optimizer.apply_gradients` примените constraints самостоятельно либо используйте
  преобразования координат из `neuraltide.optimization`.

Неотрицательность задаётся через `"min": 0.0`, единичный интервал — через
`"min": 0.0, "max": 1.0`. Для строго положительной величины удобно выбрать
положительный `min` либо `LogTransform`/`SoftplusTransform` в задаче калибровки.

## MinMaxConstraint

**Файл**: `neuraltide/constraints/param_constraints.py`

```python
from neuraltide.constraints import MinMaxConstraint

nonnegative = MinMaxConstraint(min_val=0.0, max_val=None)
unit_interval = MinMaxConstraint(min_val=0.0, max_val=1.0)
```

`MinMaxConstraint(min_val, max_val)` ограничивает значение снизу и/или сверху.
Оба аргумента обязательны в сигнатуре конструктора; отсутствующая граница
передаётся как `None`. Границы могут быть скалярами или последовательностями
поэлементных значений.

В пользовательском `params` ключи называются `min`/`max`; `_make_param`
преобразует их в аргументы `min_val`/`max_val` конструктора.

### Пример с популяцией

```python
from neuraltide.populations import IzhikevichMeanField

pop = IzhikevichMeanField(
    dt=0.5,
    params={
        "tau_pop": [1.0, 1.0],
        "alpha": [0.5, 0.5],
        "a": [0.02, 0.02],
        "b": [0.2, 0.2],
        "w_jump": [0.1, 0.1],
        "Delta_I": {
            "value": [0.5, 0.6],
            "trainable": True,
            "min": 0.01,
            "max": 2.0,
        },
        "I_ext": {"value": [1.0, 1.2], "trainable": True, "min": -2.0, "max": 2.0},
    },
)
```

`n_units` здесь выводится из длины массивов параметров и отдельно не передаётся.

### Пример с синапсом

```python
from neuraltide.synapses import TsodyksMarkramSynapse

syn = TsodyksMarkramSynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max": {"value": 0.1, "trainable": True, "min": 0.0},
        "tau_f": {"value": 20.0, "trainable": True, "min": 6.0, "max": 240.0},
        "tau_d": {"value": 5.0, "trainable": True, "min": 2.0, "max": 15.0},
        "tau_r": {"value": 200.0, "trainable": True, "min": 91.0, "max": 1300.0},
        "Uinc": {"value": 0.2, "trainable": True, "min": 0.04, "max": 0.7},
        "pconn": [[1.0, 1.0]],
        "e_r": 0.0,
    },
)
```

## Строки `constraint` в `parameter_spec`

`parameter_spec` — описательный словарь для summary и сериализации, а не
реестр классов. Встроенные синапсы возвращают в поле `constraint`
legacy-строки `"NonNegConstraint"` и `"UnitIntervalConstraint"` (а также
`"MinMaxConstraint"` или `None`) по историческим причинам. Таких публичных классов в
`neuraltide.constraints` нет: строки обозначают смысл ограничения и не предназначены
для импорта или инстанцирования. Фактический constraint переменной доступен как
`variable.constraint`; для новых параметров используйте `min`/`max` и
`MinMaxConstraint`.

```python
for variable in pop.variables:
    print(variable.name, variable.constraint)
```

Справочник преобразований координат для калибровки находится в
[optimization.md](optimization.md#преобразования-координат-параметров-transforms).
