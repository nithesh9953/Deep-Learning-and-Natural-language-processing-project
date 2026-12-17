
def neuron(x, bias):
    return int(x + bias >= 0)


def predict_xor(x1, x2):

    h1 = neuron(x1 + x2, -0.5)
    h2 = neuron(x1 + x2, -1.5)

    output = neuron(h1 - h2, -0.5)

    return output


if __name__ == "__main__":

    for x1 in [0, 1]:
        for x2 in [0, 1]:
            print(x1, x2, predict_xor(x1, x2))
