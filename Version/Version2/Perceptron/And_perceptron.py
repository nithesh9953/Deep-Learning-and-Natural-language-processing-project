
def predict_and(x1, x2):

    w1 = 1
    w2 = 1
    bias = -1.5

    z = (x1 * w1) + (x2 * w2) + bias

    return int(z >= 0)


if __name__ == "__main__":

    for x1 in [0, 1]:
        for x2 in [0, 1]:
            print(x1, x2, predict_and(x1, x2))
