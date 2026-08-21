import onnx
import numpy as np
import onnxruntime as ort

from onnx import helper, TensorProto


# ============================================================
# 1. TWORZYMY MALUTKI MODEL ONNX
# y = x * 2 + 1
# ============================================================

x = helper.make_tensor_value_info(
    "x",
    TensorProto.FLOAT,
    [1, 4]
)

y = helper.make_tensor_value_info(
    "y",
    TensorProto.FLOAT,
    [1, 4]
)


two = helper.make_tensor(
    name="two",
    data_type=TensorProto.FLOAT,
    dims=[1],
    vals=[2.0]
)

one = helper.make_tensor(
    name="one",
    data_type=TensorProto.FLOAT,
    dims=[1],
    vals=[1.0]
)


mul_node = helper.make_node(
    "Mul",
    inputs=["x", "two"],
    outputs=["tmp"]
)

add_node = helper.make_node(
    "Add",
    inputs=["tmp", "one"],
    outputs=["y"]
)


graph = helper.make_graph(
    nodes=[mul_node, add_node],
    name="TinyTestModel",
    inputs=[x],
    outputs=[y],
    initializer=[two, one]
)


model = helper.make_model(
    graph,
    opset_imports=[
        helper.make_opsetid("", 17)
    ]
)

onnx.save(model, "tiny_test.onnx")

print("Zapisano tiny_test.onnx")


# ============================================================
# 2. URUCHAMIAMY PRZEZ CORE ML
# ============================================================

session = ort.InferenceSession(
    "tiny_test.onnx",
    providers=[
        "CoreMLExecutionProvider",
        "CPUExecutionProvider"
    ]
)

print("Providers:")
print(session.get_providers())


# ============================================================
# 3. TEST
# ============================================================

input_data = np.array(
    [[1.0, 2.0, 3.0, 4.0]],
    dtype=np.float32
)

result = session.run(
    None,
    {
        "x": input_data
    }
)

print()
print("Wejście:")
print(input_data)

print()
print("Wynik:")
print(result[0])