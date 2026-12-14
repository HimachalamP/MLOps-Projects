from kfp import dsl
from kfp import compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics

# Component 1: Load and Save CIFAR-10 dataset
@dsl.component(
    base_image="tensorflow/tensorflow:2.15.0",
    packages_to_install=["numpy"]
)
def load_and_preprocess(
    train_data: Output[Dataset],
    test_data: Output[Dataset]
):
    import numpy as np
    import tensorflow as tf

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Use 10,000 train / 2,000 test images
    with open(train_data.path, "wb") as f:
        np.savez(f, x=x_train[:10000], y=y_train[:10000])
    with open(test_data.path, "wb") as f:
        np.savez(f, x=x_test[:2000], y=y_test[:2000])


# Component 2: Train CNN Model
@dsl.component(
    base_image="tensorflow/tensorflow:2.15.0",
    packages_to_install=["numpy"]
)
def train_model(
    train_data: Input[Dataset],
    epochs: int,
    batch_size: int,
    model_artifact: Output[Model]
):
    import os
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras import layers, models

    with open(train_data.path, "rb") as f:
        with np.load(f) as data:
            x_train = data["x"].astype("float32") / 255.0
            y_train = data["y"]

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size)

    temp_model_path = model_artifact.path + ".keras"
    model.save(temp_model_path)
    os.rename(temp_model_path, model_artifact.path)


# Component 3: Evaluate Model
@dsl.component(
    base_image="tensorflow/tensorflow:2.15.0",
    packages_to_install=["numpy"]
)
def evaluate_model(
    test_data: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[Metrics]
):
    import shutil
    import numpy as np
    import tensorflow as tf

    with open(test_data.path, "rb") as f:
        with np.load(f) as data:
            x_test = data["x"].astype("float32") / 255.0
            y_test = data["y"]

    temp_model_path = model_artifact.path + ".keras"
    shutil.copy(model_artifact.path, temp_model_path)
    model = tf.keras.models.load_model(temp_model_path)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    metrics.log_metric("test_loss", float(loss))
    metrics.log_metric("test_accuracy", float(accuracy))


@dsl.pipeline(
    name="cifar10-training-pipeline",
    description="CIFAR-10 classification pipeline on Kubeflow."
)
def cifar10_pipeline(epochs: int = 5, batch_size: int = 32):
    data_task = load_and_preprocess()

    train_task = train_model(
        train_data=data_task.outputs["train_data"],
        epochs=epochs,
        batch_size=batch_size
    )

    evaluate_model(
        test_data=data_task.outputs["test_data"],
        model_artifact=train_task.outputs["model_artifact"]
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=cifar10_pipeline,
        package_path="cifar10_pipeline.yaml"
    )
