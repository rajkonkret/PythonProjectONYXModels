import time
import numpy as np
import onnxruntime as ort


MODEL = "mobilenetv2-7.onnx"

# MobileNetV2: NCHW
x = np.random.rand(1, 3, 224, 224).astype(np.float32)


def benchmark(name, options, runs=100):
    session = ort.InferenceSession(
        MODEL,
        providers=[
            ("CoreMLExecutionProvider", options),
            "CPUExecutionProvider",
        ],
    )

    input_name = session.get_inputs()[0].name

    print(name)
    print("Input:", session.get_inputs()[0].shape)
    print("Providers:", session.get_providers())

    # rozgrzewka
    for _ in range(10):
        session.run(None, {input_name: x})

    start = time.perf_counter()

    for _ in range(runs):
        session.run(None, {input_name: x})

    elapsed = time.perf_counter() - start

    print(
        f"{elapsed:.4f} s total, "
        f"{elapsed / runs * 1000:.3f} ms/run"
    )
    print()


benchmark(
    "CPU ONLY",
    {
        "MLComputeUnits": "CPUOnly",
        "ModelFormat": "MLProgram",
        "RequireStaticInputShapes": "1",
    },
)

benchmark(
    "CPU + GPU",
    {
        "MLComputeUnits": "CPUAndGPU",
        "ModelFormat": "MLProgram",
        "RequireStaticInputShapes": "1",
    },
)

benchmark(
    "ALL",
    {
        "MLComputeUnits": "ALL",
        "ModelFormat": "MLProgram",
        "RequireStaticInputShapes": "1",
    },
)
benchmark(
    "CPU + ANE",
    {
        "MLComputeUnits": "CPUAndNeuralEngine",
        "ModelFormat": "MLProgram",
        "RequireStaticInputShapes": "1",
    },
)