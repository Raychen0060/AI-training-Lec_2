import json
import matplotlib.pyplot as plt

def plot_loss_curves(plain_file, resnet_file):
    with open(plain_file, 'r') as f:
        plain_data = json.load(f)
    with open(resnet_file, 'r') as f:
        resnet_data = json.load(f)

    plain_train_loss = plain_data["history"]["train_loss"]
    plain_val_loss = plain_data["history"]["val_loss"]
    
    resnet_train_loss = resnet_data["history"]["train_loss"]
    resnet_val_loss = resnet_data["history"]["val_loss"]

    epochs = range(1, len(plain_train_loss) + 1)
    depth = plain_data["meta"]["depth"]

    plt.figure(figsize=(10, 6))

    # plot Training Loss
    plt.plot(epochs, plain_train_loss, 'b--', label='Plain Net (Train)')
    plt.plot(epochs, resnet_train_loss, 'orange', linestyle='--', label='ResNet (Train)')

    # plot Validation Loss
    plt.plot(epochs, plain_val_loss, 'b-', marker='o', label='Plain Net (Val)')
    plt.plot(epochs, resnet_val_loss, 'orange', marker='s', label='ResNet (Val)')

    plt.title(f'Loss Curve Comparison at Depth = {depth} (Gap Disappears)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig(f'loss_comparison_depth_{depth}.png', dpi=300, bbox_inches='tight')
    print(f"比較圖已成功儲存為 loss_comparison_depth_{depth}.png")
    plt.show()

if __name__ == "__main__":
    plot_loss_curves('plain_history.json', 'resnet_history.json')
