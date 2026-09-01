import time
import numpy as np
import onnxruntime as ort

MODEL = "tiny_test.onnx"

x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)


def benchmark(name, coreml_options, runs=1000):
    session = ort.InferenceSession(
        MODEL,
        providers=[
            ("CoreMLExecutionProvider", coreml_options),
            "CPUExecutionProvider",
        ],
    )

    input_name = session.get_inputs()[0].name

    # rozgrzewka
    for _ in range(20):
        session.run(None, {input_name: x})
        # print(session.run(None, {input_name: x}))


    start = time.perf_counter()

    for _ in range(runs):
        session.run(None, {input_name: x})

    elapsed = time.perf_counter() - start

    print(
        f"{name:15}: {elapsed:.6f} s "
        f"({elapsed / runs * 1000:.4f} ms/run)"
    )

benchmark(
    "CPU only",
    {
        "MLComputeUnits": "CPUOnly",
        "ModelFormat": "MLProgram",
    }
)

benchmark(
    "CPU + GPU",
    {
        "MLComputeUnits": "CPUAndGPU",
        "ModelFormat": "MLProgram",
    }
)

benchmark(
    "ALL",
    {
        "MLComputeUnits": "ALL",
        "ModelFormat": "MLProgram",
    }
)
