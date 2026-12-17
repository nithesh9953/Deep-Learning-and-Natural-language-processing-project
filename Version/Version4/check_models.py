
from Perceptron.And_perceptron import predict_and
from Perceptron.Or_perceptron import predict_or
from MLp.xor_mlp import predict_xor

print("All models imported successfully!")

print("X1  X2  AND  OR  XOR")

for a in [0, 1]:
    for b in [0, 1]:

        print(
            a, b,
            predict_and(a, b),
            predict_or(a, b),
            predict_xor(a, b),
            sep="   "
        )

print("Model verification completed!")
