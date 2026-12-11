"""Keras model builders: Baseline, Paper MLP (Auvee et al. 2026), Improved MLP."""
from tensorflow.keras import layers, metrics, models, optimizers, regularizers


def _compile(model):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", metrics.AUC(name="auc")],
    )
    return model


def build_baseline_mlp(input_dim):
    """1 hidden layer (32, ReLU), no regularization."""
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="Baseline_MLP")
    return _compile(model)


def build_paper_mlp(input_dim):
    """Auvee et al. (2026): 3 x 300 neurons, tanh, L2=0.001, Adam lr=0.001."""
    l2_reg = regularizers.l2(0.001)
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(300, activation="tanh", kernel_regularizer=l2_reg),
        layers.Dense(300, activation="tanh", kernel_regularizer=l2_reg),
        layers.Dense(300, activation="tanh", kernel_regularizer=l2_reg),
        layers.Dense(1, activation="sigmoid"),
    ], name="Paper_MLP_300x3")
    return _compile(model)


def build_improved_mlp(input_dim):
    """Funnel 128->64->32 + BatchNorm + Swish + progressive Dropout + L2."""
    l2_reg = regularizers.l2(0.001)
    inputs = layers.Input(shape=(input_dim,))
    x = inputs
    for units, drop in [(128, 0.35), (64, 0.30), (32, 0.20)]:
        x = layers.Dense(units, kernel_regularizer=l2_reg, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Dropout(drop)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="Improved_MLP_Bonus")
    return _compile(model)
