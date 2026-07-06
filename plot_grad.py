import json
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def plot_gradients(plain_file, resnet_file):
    with open(plain_file, 'r') as f:
        plain_data = json.load(f)
    with open(resnet_file, 'r') as f:
        resnet_data = json.load(f)

    layers = sorted([int(k) for k in plain_data.keys()])
    
    plain_norms = [plain_data[str(i)] for i in layers]
    resnet_norms = [resnet_data[str(i)] for i in layers]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, plain_norms, label='Plain Net', marker='o', linestyle='--')
    plt.plot(layers, resnet_norms, label='ResNet', marker='s', linestyle='-')

    plt.xticks(layers)

    plt.xlabel('Layer Index')
    plt.ylabel('Gradient Norm')
    plt.title('Gradient Norm Comparison: Plain vs ResNet')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)

    plt.savefig('grad_comparison.png')
    print("比較圖已成功儲存為 grad_comparison.png")
    plt.show()

if __name__ == "__main__":
    plot_gradients('plain_grad_norms.json', 'resnet_grad_norms.json')
