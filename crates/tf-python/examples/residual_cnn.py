"""Train the same 6x6 line classifier as the Rust residual_cnn example."""

import tensorflow_rs as tf


def images(brightness):
    x, y = [], []
    for label in range(2):
        for position in range(6):
            y.append(label)
            x.append(
                [
                    [
                        [brightness if (col if label == 0 else row) == position else 0.0]
                        for col in range(6)
                    ]
                    for row in range(6)
                ]
            )
    return x, y


def main():
    tf.random.set_seed(42)
    layers = tf.keras.layers
    x = tf.keras.Input(shape=(6, 6, 1))
    stem = layers.Conv2D(1, 4, padding="same", activation="relu")(x)
    branch = layers.Conv2D(4, 4, padding="same", activation="relu")(stem)
    branch = layers.Conv2D(4, 4, padding="same")(branch)
    out = layers.Activation("relu")(stem + branch)
    logits = layers.Dense(6 * 6 * 4, 2)(layers.Flatten()(out))
    model = tf.keras.Model(x, logits)
    print(model.summary())
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", learning_rate=0.01)
    losses = model.fit(
        *images(1.0), epochs=15, batch_size=4, prefetch=2, log_dir="logs/residual-python"
    )
    dimmed, labels = images(0.7)
    scores = model.predict(dimmed).to_list()
    correct = sum(row.index(max(row)) == label for row, label in zip(scores, labels))
    print(f"Loss {losses[0]:.6f} -> {losses[-1]:.6f}, dimmed images: {correct}/12 correct")


if __name__ == "__main__":
    main()
