"""
Construction of recurrent (multi step) models.

Two keras models are built:

- The **step model** `rnn_step` maps `[sequence, *states] -> [prediction, *states]` for a sequence of
  any length. It is the model that is saved and used in AgentLib-MPC, which applies it one step at a
  time and warms its states up on the measured past.
- The **sequence model** wraps the step model for training and evaluation. It starts from zero
  states, warms up on the first `warmup` steps of a sequence (not part of the loss) and predicts the
  following `horizon` steps:

  - An output 'Change(T)' is accumulated to the trajectory of T, starting from the measured value
    T(t0), so the model can be trained on the trajectory.
  - If a predicted feature is also an input of the model, it is fed back during the prediction
    (closed loop), as in an MPC. During the warmup the measured values are used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from physXAI.expr import Expr
from physXAI.expr.core import BuildContext
from physXAI.models.ann.configs.ann_model_configs import RNNModelConstruction_config

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras  # noqa: E402

STEP_MODEL_NAME = "rnn_step"
RNN_LAYERS = {"RNN": keras.layers.SimpleRNN, "GRU": keras.layers.GRU, "LSTM": keras.layers.LSTM}


def input_variance(X: np.ndarray) -> np.ndarray:
    """
    Variance per input column for the normalization, 1 for a (nearly) constant column, as in the single step models
    (`expr.blocks`, `ann_models.output_scale`). A floor like 1e-12 would scale a constant input by 1e6, so that any
    later deviation from the training value (e.g. a rounded value) would hit the network with a huge normalized input.
    """
    variance = np.asarray(X, dtype=np.float64).var(axis=0)
    return np.where(variance > 1e-12, variance, 1.0)


def number_of_states(rnn_layer: str) -> int:
    """Number of state tensors a recurrent layer carries between two time steps (2 for an LSTM)."""
    return 2 if rnn_layer == "LSTM" else 1


@dataclass
class SequenceSpec:
    """
    Describes the in- and outputs of a recurrent model.

    Attributes:
        n_inputs: Number of input features.
        difference: Per output, whether it is the change of its feature.
        feedback: Pairs (input index, output index) of predicted features which are also inputs.
        absolute: Whether the start values of the features are known (trajectories are absolute).
    """

    n_inputs: int
    difference: list[bool]
    feedback: list[tuple[int, int]]
    absolute: bool

    @property
    def n_outputs(self) -> int:
        return len(self.difference)

    @classmethod
    def from_training_data(cls, td) -> SequenceSpec:
        feedback = [(td.inputs.index(f), j) for j, f in enumerate(td.features) if f in td.inputs]
        return cls(len(td.inputs), list(td.difference), feedback, bool(td.absolute))


def build_step_model(
    config: dict, td, feature_architecture: list[Expr] | None = None, name: str = STEP_MODEL_NAME
) -> keras.Model:
    """
    Builds the step model `[sequence, *states] -> [prediction, *states]`.

    Args:
        config: Settings, validated by `RNNModelConstruction_config` (rnn_units, rnn_layer).
        td: `TrainingDataMultiStep`, used for the normalization of in- and outputs.
        feature_architecture: Expressions (`physXAI.expr`) building the inputs of the recurrent layer
                              out of the input features. Defaults to the normalized inputs.
        name: Name of the model.
    """
    config = RNNModelConstruction_config.model_validate(config).model_dump()
    units, rnn_layer = config["rnn_units"], config["rnn_layer"]
    n_inputs, n_outputs = len(td.inputs), len(td.outputs)
    X = td.X_train_single
    targets = td.targets("train").reshape(-1, n_outputs)

    # AgentLib-MPC recognizes input layers by 'input' in their name
    sequence = keras.Input(shape=(None, n_inputs), name="sequence_input")
    states = [keras.Input(shape=(units,), name=f"state_input_{i}") for i in range(number_of_states(rnn_layer))]

    if feature_architecture is None:
        normalization = keras.layers.Normalization(mean=X.mean(axis=0), variance=input_variance(X))
        features = normalization(sequence)
    else:
        # the expressions slice the features they need out of the last axis, so they work on
        # sequences as well as on single time steps
        ctx = BuildContext(sequence, td.inputs, {c: X[:, i] for i, c in enumerate(td.inputs)})
        channels = [ctx.tensor(expression) for expression in feature_architecture]
        features = channels[0] if len(channels) == 1 else keras.layers.Concatenate()(channels)

    rnn = RNN_LAYERS[rnn_layer](units, return_sequences=True, return_state=True)
    hidden, *new_states = rnn(features, initial_state=states)
    prediction = keras.layers.Dense(n_outputs)(hidden)
    # plain floats: a Rescaling layer holding tensors cannot be serialized
    scale = [float(v) for v in np.maximum(targets.std(axis=0), 1e-12)]
    offset = [float(v) for v in targets.mean(axis=0)]
    prediction = keras.layers.Rescaling(
        scale=scale if n_outputs > 1 else scale[0], offset=offset if n_outputs > 1 else offset[0]
    )(prediction)
    return keras.Model([sequence, *states], [prediction, *new_states], name=name)


#: Kinds of terms of the physics-inspired module of a PCNN and the sign of their effect
PCNN_TERMS = {"heating": 1.0, "cooling": -1.0, "loss": 1.0}
#: Name of the dense layer holding the (relative) physical parameters of a PCNN
PCNN_PHYSICS_LAYER = "dense_pcnn_physics"


@dataclass
class PCNNTerm:
    """
    One term of the energy accumulator of a PCNN.

    Attributes:
        kind: 'heating' (+ s * u), 'cooling' (- s * u) or 'loss' (+ s * (T_x - T), e.g. the outside temperature).
        input: Index of the input feature in the sequence, None for a term given by an expression.
        initial: Initial value of the parameter s per time step (> 0). The trained parameter is
                 `initial * weight`, the weight starts at 1 (s = s0 * s~ as in Di Natale et al. 2022).
        flow: Only for a loss: index of a flow input (>= 0) that scales the term, + s * flow * (T_x - T), e.g. the
              air flow of a ventilation with the supply temperature T_x. None: a constant conductance.
        expression: Only for heating and cooling: a data only expression (`physXAI.expr`) of the inputs giving u,
                    e.g. the heat output of a heater from its data sheet map (it may depend on the predicted
                    feature T). None: u is the input `input`.
        name: Name of the term (the input or the name of the expression).
    """

    kind: str
    input: int | None
    initial: float
    flow: int | None = None
    expression: Expr | None = None
    name: str = ""

    def input_indices(self, td) -> list[int]:
        """Indices of the inputs the term reads (input or the variables of the expression, and the flow)."""
        if self.expression is not None:
            used = [td.inputs.index(v) for v in self.expression.free_vars()]
        else:
            used = [self.input]
        return used + ([self.flow] if self.flow is not None else [])


#: Kinds of the unforced dynamics f of a PCNN (`build_pcnn_step_model`)
PCNN_F = ("rnn", "monotone_rnn", "cmnn")


def pcnn_f_inputs(td, terms: list[PCNNTerm], f: str = "rnn", monotonicities: dict[str, int] | None = None) -> list[int]:
    """
    Indices of the inputs of the unforced dynamics f of a PCNN: the inputs that are no part of the energy accumulator
    (the predicted feature, the inputs of the terms, the variables of their expressions and their flows), plus the
    inputs with a monotonicity, which may also be part of it (e.g. the outside temperature of a loss). 'rnn' also sees
    D, which is not counted here.
    """
    monotonicities = dict(monotonicities or {})
    unknown = set(monotonicities) - set(td.inputs)
    if unknown:
        raise ValueError(f"Monotonicities of f for {sorted(unknown)}, which are no inputs of the data {td.inputs}.")
    feature = td.inputs.index(td.features[0])
    if td.features[0] in monotonicities:
        raise ValueError(f"f cannot be monotone in the predicted feature '{td.features[0]}'.")
    used = {feature, *(i for term in terms for i in term.input_indices(td))}
    return [i for i, name in enumerate(td.inputs) if i not in used or name in monotonicities]


def build_pcnn_step_model(
    config: dict,
    td,
    terms: list[PCNNTerm],
    name: str = STEP_MODEL_NAME,
    f: str = "rnn",
    monotonicities: dict[str, int] | None = None,
) -> keras.Model:
    """
    Builds the step model of a physically consistent neural network (PCNN, Di Natale et al. 2022,
    Applied Energy 325, 119806), `[sequence, E, *states of f] -> [change of T, E, *states of f]`.

    The predicted feature T (input and output `Change(T)`) is the sum of the unforced dynamics D and the
    energy accumulator E:

        E(k+1) = E(k) + sum_heating a * u(k) - sum_cooling d * u(k) + sum_losses b * [V(k)] * (T_x(k) - T(k))
        D(k+1) = D(k) + f(D(k), x(k)),   D(k) = T(k) - E(k)

    A loss can be scaled by a flow V (e.g. a ventilation, `PCNNTerm.flow`). With a, b, d > 0 and 1 - sum b > 0, T
    increases with heating, decreases with cooling and increases with the temperatures T_x over the whole horizon,
    for any f. The parameters work in physical units, f on normalized values. Kinds of f:

    - 'rnn': a recurrent layer (`rnn_layer`) on D and the remaining inputs x, which excludes the controls, the
      temperatures of the losses and their flows (as in the paper).
    - 'monotone_rnn': D(k+1) = D(k) + g(x(0..k)) with a recurrent cell that is monotone in the inputs of
      `monotonicities` ({input: 1 increasing | -1 decreasing}, also inputs of the losses such as the outside
      temperature) and free in the remaining x: SimpleRNN (tanh) with sign constrained input weights of the monotone
      inputs, non negative recurrent weights and a non negative output layer.
    - 'cmnn': D(k+1) = D(k) + g(x(k)) with a constrained monotonic network (`px.MonotoneMLP`), no memory of its own.

    In both monotone kinds f does not see D: D only accumulates g, the decay of its share of T comes from the losses
    in E, which act on the whole T. A decay of D of its own (-lambda * D) would count it twice and turn a pulse of a
    monotone input into a negative effect after some hours, for every lambda > 0. So with
    T(k+1) = T(k) + increment(T(k), ...) + g(k), dT(k+1)/dT(k) = 1 - sum b > 0 and g monotone, T is monotone in
    these inputs over the whole horizon.

    A heating or cooling input u can also be an expression of the inputs (`PCNNTerm.expression`, e.g. a data sheet
    map of a heater, which may depend on T); it is built from the layers of `physXAI.expr`.

    Only keras layers translated by AgentLib-MPC are used (input slices, constants, subtract, multiply,
    concatenate, dense, simple_rnn, lstm, gru, normalization, rescaling, add, and divide and power in expressions),
    the layer names carry their types.

    Args:
        config: Settings, validated by `RNNModelConstruction_config` (rnn_units, rnn_layer of f; for 'cmnn' the
                units are the neurons of its hidden layer).
        td: `TrainingDataMultiStep` with one output `Change(T)` and T as input.
        terms: The terms of the energy accumulator.
        name: Name of the model.
        f: Kind of the unforced dynamics, see above.
        monotonicities: Monotone inputs of f ('monotone_rnn' and 'cmnn' only).
    """
    from physXAI.models.ann.keras_models.keras_models import ConstantLayer, InputSliceLayer

    if f not in PCNN_F:
        raise ValueError(f"Unknown f '{f}', use one of {PCNN_F}.")
    monotonicities = dict(monotonicities or {})
    if f == "rnn" and monotonicities:
        raise ValueError("Monotonicities need a monotone f ('monotone_rnn' or 'cmnn').")
    if any(v not in (-1, 1) for v in monotonicities.values()):
        raise ValueError(f"Monotonicities are 1 or -1, got {monotonicities}.")
    config = RNNModelConstruction_config.model_validate(config).model_dump()
    units, rnn_layer = config["rnn_units"], config["rnn_layer"]
    if f == "monotone_rnn":
        rnn_layer = "RNN"
    n_inputs = len(td.inputs)
    X = td.X_train_single
    feature = td.inputs.index(td.features[0])
    change = td.targets("train").reshape(-1)

    sequence = keras.Input(shape=(None, n_inputs), name="sequence_input")
    energy_state = keras.Input(shape=(1,), name="state_input_0")
    n_states = 0 if f == "cmnn" else number_of_states(rnn_layer)
    states = [keras.Input(shape=(units,), name=f"state_input_{i + 1}") for i in range(n_states)]

    # --- physics-inspired module: increment of the energy accumulator in physical units -----------
    temperature = InputSliceLayer([feature], name="input_slice_pcnn_feature")(sequence)
    # expressions of terms slice their variables out of the last axis, so they work on sequences and single steps
    ctx = BuildContext(sequence, td.inputs)
    scaled = list()
    for j, term in enumerate(terms):
        if term.expression is not None:
            column = ctx.tensor(term.expression)
        else:
            column = InputSliceLayer([term.input], name=f"input_slice_pcnn_term_{j}")(sequence)
        if term.kind == "loss":
            column = keras.layers.Subtract(name=f"subtract_pcnn_gradient_{j}")([column, temperature])
            if term.flow is not None:
                flow = InputSliceLayer([term.flow], name=f"input_slice_pcnn_flow_{j}")(sequence)
                column = keras.layers.Multiply(name=f"multiply_pcnn_flow_{j}")([flow, column])
        initial = keras.layers.Multiply(name=f"multiply_pcnn_scale_{j}")
        constant = ConstantLayer(
            value=PCNN_TERMS[term.kind] * term.initial, shape=(1,), name=f"constant_pcnn_scale_{j}"
        )
        scaled.append(initial([column, constant(column)]))
    physics = scaled[0] if len(scaled) == 1 else keras.layers.Concatenate(name="concatenate_pcnn_physics")(scaled)
    increment = keras.layers.Dense(
        1,
        use_bias=False,
        kernel_initializer="ones",
        kernel_constraint=keras.constraints.NonNeg(),
        name=PCNN_PHYSICS_LAYER,
    )(physics)
    # E(k+1) = E(k) + increment(k): a linear recurrent layer with fixed weights 1
    accumulator = keras.layers.SimpleRNN(
        1,
        activation="linear",
        use_bias=False,
        kernel_initializer="ones",
        recurrent_initializer="ones",
        return_sequences=True,
        return_state=True,
        trainable=False,
        name="simple_rnn_pcnn_energy",
    )
    energy_next, new_energy_state = accumulator(increment, initial_state=[energy_state])
    energy = keras.layers.Subtract(name="subtract_pcnn_energy")([energy_next, increment])
    unforced = keras.layers.Subtract(name="subtract_pcnn_unforced")([temperature, energy])

    # --- black-box module f(D, x) ----------------------------------------------------------------
    others = pcnn_f_inputs(td, terms, f, monotonicities)
    if f == "rnn":
        columns = [feature, *others]
        if others:
            disturbances = InputSliceLayer(others, name="input_slice_pcnn_disturbances")(sequence)
            features = keras.layers.Concatenate(name="concatenate_pcnn_unforced")([unforced, disturbances])
        else:
            features = unforced
    else:
        if not others:
            raise ValueError("f has no inputs: give monotonicities or leave inputs out of the energy accumulator.")
        columns = others
        features = InputSliceLayer(others, name="input_slice_pcnn_disturbances")(sequence)
    # the normalization scales by a positive factor, so it keeps the monotonicity
    normalized = keras.layers.Normalization(
        mean=X[:, columns].mean(axis=0),
        variance=input_variance(X[:, columns]),
        name="normalization_pcnn",
    )(features)
    signs = [monotonicities.get(td.inputs[i], 0) for i in columns]
    new_states = list()
    if f == "rnn":
        prefix = {"RNN": "simple_rnn", "GRU": "gru", "LSTM": "lstm"}[rnn_layer]
        rnn = RNN_LAYERS[rnn_layer](units, return_sequences=True, return_state=True, name=f"{prefix}_pcnn_unforced")
        hidden, *new_states = rnn(normalized, initial_state=states)
        unforced_change = keras.layers.Dense(1, name="dense_pcnn_unforced")(hidden)
    elif f == "monotone_rnn":
        from physXAI.models.ann.keras_models.keras_models import NonNegPartial

        # tanh is increasing; the recurrent weights start at 0.9 * identity (non negative, memory of ~10 steps)
        rnn = keras.layers.SimpleRNN(
            units,
            activation="tanh",
            kernel_constraint=NonNegPartial(signs),
            recurrent_constraint=keras.constraints.NonNeg(),
            recurrent_initializer=keras.initializers.Identity(gain=0.9),
            return_sequences=True,
            return_state=True,
            name="simple_rnn_pcnn_unforced",
        )
        hidden, *new_states = rnn(normalized, initial_state=states)
        unforced_change = keras.layers.Dense(
            1, kernel_constraint=keras.constraints.NonNeg(), name="dense_pcnn_unforced"
        )(hidden)
    else:
        from physXAI.expr.blocks import MonotoneMLP

        names = [td.inputs[i] for i in columns]
        mlp = MonotoneMLP(
            names,
            monotonicities={n: s for n, s in zip(names, signs, strict=True) if s},
            n_neurons=units,
            normalize=False,  # normalized above
        )
        # the block reads its inputs by name from the normalized columns of f
        ctx = BuildContext(normalized, names)
        unforced_change = ctx.tensor(mlp)
    unforced_change = keras.layers.Rescaling(scale=float(max(change.std(), 1e-12)), offset=0.0, name="rescaling_pcnn")(
        unforced_change
    )
    prediction = keras.layers.Add(name="add_pcnn_change")([unforced_change, increment])
    return keras.Model([sequence, energy_state, *states], [prediction, new_energy_state, *new_states], name=name)


def pcnn_initial_values(step_model: keras.Model) -> list[float]:
    """
    Initial values of the parameters of the energy accumulator per time step, as built into the model (the constants
    `constant_pcnn_scale_<j>`). They are read from the model, since the initial rates of a loaded model may have been
    estimated from other data than the current one.
    """
    n_terms = int(step_model.get_layer(PCNN_PHYSICS_LAYER).get_weights()[0].shape[0])
    return [
        abs(float(np.ravel(step_model.get_layer(f"constant_pcnn_scale_{j}").get_weights()[0])[0]))
        for j in range(n_terms)
    ]


def pcnn_parameters(step_model: keras.Model, terms: list[PCNNTerm] | None = None) -> list[float]:
    """
    Trained parameters of the energy accumulator per time step: the trained factor times the initial value built into
    the model, in the order of the terms of the model.

    Args:
        step_model: The PCNN step model.
        terms: Optional terms of the model, only to check their number.
    """
    weights = step_model.get_layer(PCNN_PHYSICS_LAYER).get_weights()[0][:, 0]
    initial = pcnn_initial_values(step_model)
    if terms is not None and len(terms) != len(weights):
        raise ValueError(f"The PCNN holds {len(weights)} terms, the model settings define {len(terms)}.")
    return [float(w * s) for w, s in zip(weights, initial, strict=True)]


def state_sizes(step_model: keras.Model) -> list[int]:
    """Sizes of the states of a step model."""
    return [int(t.shape[-1]) for t in step_model.inputs[1:]]


@keras.saving.register_keras_serializable(package="physXAI")
class ZeroStates(keras.layers.Layer):
    """Zero states (batch, size) for every size, with the batch size of the input."""

    def __init__(self, sizes: list[int], **kwargs):
        super().__init__(**kwargs)
        self.sizes = [int(s) for s in sizes]

    def call(self, inputs):
        batch = keras.ops.shape(inputs)[0]
        return [keras.ops.zeros((batch, size), dtype=inputs.dtype) for size in self.sizes]

    def get_config(self):
        return {**super().get_config(), "sizes": self.sizes}


@keras.saving.register_keras_serializable(package="physXAI")
class TimeSlice(keras.layers.Layer):
    """Steps [start, stop) of a sequence (batch, steps, features)."""

    def __init__(self, start: int = 0, stop: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self.start, self.stop = int(start), None if stop is None else int(stop)

    def call(self, inputs):
        return inputs[:, self.start : self.stop, :]

    def get_config(self):
        return {**super().get_config(), "start": self.start, "stop": self.stop}


@keras.saving.register_keras_serializable(package="physXAI")
class Accumulate(keras.layers.Layer):
    """Trajectory of the features: start value plus the accumulated changes (absolute outputs as they are)."""

    def __init__(self, difference: list[bool], **kwargs):
        super().__init__(**kwargs)
        self.difference = [bool(d) for d in difference]

    def call(self, prediction, initial):
        mask = keras.ops.convert_to_tensor(np.asarray(self.difference, dtype="float32").reshape(1, 1, -1))
        accumulated = initial[:, None, :] + keras.ops.cumsum(prediction, axis=1)
        return mask * accumulated + (1.0 - mask) * prediction

    def get_config(self):
        return {**super().get_config(), "difference": self.difference}


class ClosedLoopCell(keras.layers.Layer):
    """
    RNN cell applying the step model one step at a time and feeding predicted features back.

    State: `[values of the predicted features, *states of the step model]`.
    Input: one row of input features; the fed back features are replaced by the predicted values.
    Output: [trajectory of the predicted features, outputs of the step model].
    """

    def __init__(self, step_model: keras.Model, spec: SequenceSpec, **kwargs):
        super().__init__(**kwargs)
        self.step_model = step_model
        slots = np.zeros((spec.n_outputs, spec.n_inputs), dtype="float32")
        for i, j in spec.feedback:
            slots[j, i] = 1.0
        self.slots = slots
        self.mask = slots.sum(axis=0, keepdims=True)
        self.difference = np.asarray(spec.difference, dtype="float32").reshape(1, -1)
        self.state_size = [spec.n_outputs, *state_sizes(step_model)]
        self.output_size = 2 * spec.n_outputs

    def call(self, inputs, states):
        values, *rnn_states = states
        row = inputs * (1.0 - self.mask) + keras.ops.matmul(values, self.slots)
        prediction, *rnn_states = self.step_model([row[:, None, :], *rnn_states])
        prediction = prediction[:, 0, :]
        values = self.difference * (values + prediction) + (1.0 - self.difference) * prediction
        return keras.ops.concatenate([values, prediction], axis=-1), [values, *rnn_states]


@keras.saving.register_keras_serializable(package="physXAI")
class TakeFeatures(keras.layers.Layer):
    """Features [start, stop) of the last axis."""

    def __init__(self, start: int, stop: int, **kwargs):
        super().__init__(**kwargs)
        self.start, self.stop = int(start), int(stop)

    def call(self, inputs):
        return inputs[..., self.start : self.stop]

    def get_config(self):
        return {**super().get_config(), "start": self.start, "stop": self.stop}


def needs_initial(spec: SequenceSpec, trajectory: bool) -> bool:
    """Whether the sequence model needs the start values of the predicted features."""
    return bool(spec.feedback) or (trajectory and spec.absolute and any(spec.difference))


def build_sequence_model(
    step_model: keras.Model, spec: SequenceSpec, warmup: int, horizon: int, trajectory: bool = True
) -> keras.Model:
    """
    Wraps the step model for the prediction of sequences (see the module docstring).

    Args:
        step_model: The step model.
        spec: In- and outputs of the model.
        warmup: Number of warmup steps.
        horizon: Number of predicted steps.
        trajectory: If True (and the start values are known), the model returns the trajectories of
                    the predicted features, else the outputs of the step model (e.g. the changes).

    Returns:
        keras.Model: [sequence (batch, warmup + horizon, inputs), start values (batch, outputs) if
        `needs_initial`] -> (batch, horizon, outputs).
    """
    trajectory = trajectory and spec.absolute
    sequence = keras.Input(shape=(warmup + horizon, spec.n_inputs), name="sequence")
    inputs = [sequence]
    initial = None
    if needs_initial(spec, trajectory):
        initial = keras.Input(shape=(spec.n_outputs,), name="initial")
        inputs.append(initial)
    states = ZeroStates(state_sizes(step_model))(sequence)

    if not spec.feedback:
        # open loop: the whole sequence in one pass, starting from zero states
        prediction, *_ = step_model([sequence, *states])
        if warmup:
            prediction = TimeSlice(warmup)(prediction)
        if trajectory and any(spec.difference):
            prediction = Accumulate(spec.difference)(prediction, initial)
        output = prediction
    else:
        # warmup on the measured past, then closed loop over the horizon
        if warmup:
            _, *states = step_model([TimeSlice(0, warmup)(sequence), *states])
        future = TimeSlice(warmup)(sequence) if warmup else sequence
        cell = ClosedLoopCell(step_model, spec)
        result = keras.layers.RNN(cell, return_sequences=True)(future, initial_state=[initial, *states])
        start = 0 if trajectory else spec.n_outputs
        output = TakeFeatures(start, start + spec.n_outputs)(result)
    return keras.Model(inputs, output, name="rnn_sequence")


def find_step_model(model: keras.Model) -> keras.Model:
    """The step model of a sequence model (or the model itself, if it is a step model)."""
    if model.name == STEP_MODEL_NAME:
        return model
    try:
        return model.get_layer(STEP_MODEL_NAME)
    except ValueError:
        pass
    for layer in model.layers:
        if isinstance(layer, keras.layers.RNN) and isinstance(layer.cell, ClosedLoopCell):
            return layer.cell.step_model
    raise ValueError(f"The model '{model.name}' holds no step model '{STEP_MODEL_NAME}'.")


def sequence_inputs(td, split: str, spec: SequenceSpec, trajectory: bool, horizon=None, stride=None):
    """Inputs of the sequence model and the matching truth for a split (None if the split is empty)."""
    data = td.sequences(split, horizon, stride)
    if data is None:
        return None
    X, targets, initial = data
    trajectory = trajectory and spec.absolute
    x = [X, initial] if needs_initial(spec, trajectory) else X
    y = td.trajectory(targets, initial) if trajectory else targets
    return x, y


def predict_sequences(model: keras.Model, td, horizon: int, stride: int) -> dict:
    """
    Predicts the trajectories of all sequences of `horizon` steps.

    Returns:
        dict: {split: (prediction, truth)}, both of shape (sequences, horizon, outputs).
    """
    from physXAI.preprocessing.splitting import SPLITS

    step_model = find_step_model(model)
    spec = SequenceSpec.from_training_data(td)
    network = build_sequence_model(step_model, spec, td.warmup_width, horizon, trajectory=True)
    predictions = dict()
    for split in SPLITS:
        data = sequence_inputs(td, split, spec, True, horizon, stride)
        if data is not None:
            predictions[split] = (network.predict(data[0], verbose=0, batch_size=1024), data[1])
    return predictions


def evaluate_sequences(model: keras.Model, td) -> None:
    """
    Evaluates a recurrent model on the sequences of `td` as it is applied in an MPC: warmup on the
    measured past, closed loop for fed back features, accumulated changes. Stores the predictions,
    the metrics (`MetricsMultiStep`) and the errors over the evaluation horizon (`HorizonMetrics`).
    """
    from physXAI.evaluation.metrics import MetricsMultiStep
    from physXAI.evaluation.rollout import HorizonMetrics

    label = predict_sequences(model, td, td.label_width, td.stride)

    def prediction(split):
        return label[split][0] if split in label else None

    td.add_predictions(prediction("train"), prediction("val"), prediction("test"))
    td.add_metrics(MetricsMultiStep(td))

    if td.eval_horizon == td.label_width and td.eval_stride == td.stride:
        horizon = label
    else:
        horizon = predict_sequences(model, td, td.eval_horizon, td.eval_stride)
    td.horizon_predictions = horizon
    if horizon:
        features = td.features if td.absolute else td.outputs
        td.horizon_metrics = HorizonMetrics(horizon, td.time_step, features)
