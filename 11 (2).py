import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])

def train(y):
    w = np.zeros(2)
    b = 0
    lr = 0.1
    epoch = 0

    while True:
        error_count = 0
        epoch+=1
        print("Epoch", epoch)

        for i in range(len(X)):
            net = np.dot(X[i], w) + b
            output = 1 if net >= 0 else 0

            error = y[i] - output

            if error != 0:
                error_count += 1

            w += lr * error * X[i]
            b += lr * error

            print(X[i], "Target:", y[i], "Output:", output)

        if error_count == 0:
            break
    
    # print("Final Weights:", w)
    # print("Final Bias:", b)
    #testing

print("AND Gate")
train(np.array([0,0,0,1]))

print("\nOR Gate")
train(np.array([0,1,1,1]))