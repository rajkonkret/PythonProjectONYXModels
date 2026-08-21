import onnxruntime as ort

print(ort.get_available_providers())

# print(session.get_providers())
session = ort.InferenceSession(
    "tiny_test.onnx",
    providers=[
        "CoreMLExecutionProvider",
        "CPUExecutionProvider"
    ]
)

print(session.get_providers())

providers = [
    (
        "CoreMLExecutionProvider",
        {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "RequireStaticInputShapes": "1",
            "ProfileComputePlan": "1",
        }
    ),
    "CPUExecutionProvider",
]