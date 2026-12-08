import matplotlib.pyplot as plt
import numpy as np

def plot_aucs(aucs, title='Validation AUC'):
    epochs = np.arange(1, len(aucs) + 1)
    plt.plot(epochs, aucs)
    plt.xlabel('epoch')
    plt.ylabel('AUC')
    plt.title(title)
    plt.show()

def plot_loss(losses, title="Training loss"):
    epochs = np.arange(1, len(losses) + 1)
    plt.plot(epochs, losses)
    plt.title(title)
    plt.show()

