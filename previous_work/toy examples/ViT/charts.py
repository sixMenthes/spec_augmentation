import matplotlib.pyplot as plt


def plot_training_losses(losses, accuracy, val_losses, val_accuracy):
    fig, (ax1, ax2) = plt.subplots(1, 2)

    ax1.plot([x for x in range(len(losses))], losses, label="Training loss")
    ax1.plot([x for x in range(len(val_losses))], val_losses, label="Validation loss")
    ax1.set_title("Losses")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")

    ax2.plot([x for x in range(len(accuracy))], accuracy, label="Training accuracy")
    ax2.plot([x for x in range(len(val_accuracy))], val_accuracy, label="Validation accuracy")
    ax2.set_title("Training accuracy")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Accuracy")

    plt.legend()

    plt.savefig("training_info.png")
    plt.close()



