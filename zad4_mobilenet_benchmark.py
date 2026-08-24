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
        # print(session.run(None, {input_name: x}))

    elapsed = time.perf_counter() - start

    print(
        f"{elapsed:.4f} s total, "
        f"{elapsed / runs * 1000:.3f} ms/run"
    )
    print()

    # sprawdzanie jakie klasy w odpowiedzi
    # outputs = session.run(None, {input_name: x})
    # logits = outputs[0][0]
    #
    # top5 = np.argsort(logits)[-5:][::-1]
    #
    # print("Kształt:", outputs[0].shape)
    # print("Top 5 klas:")
    #
    # for class_id in top5:
    #     print(
    #         f"klasa {class_id}: "
    #         f"logit {logits[class_id]:.4f}")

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