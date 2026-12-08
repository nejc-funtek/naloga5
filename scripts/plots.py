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

def plot_roc(fpr, tpr):
    plt.scatter(fpr, tpr, label='model')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.plot(np.array([0, 1]), np.array([0, 1]), linestyle='dashed', color='k', label='random guessing')
    plt.scatter(0,1, color='r', label='perfect classifier')
    plt.legend()
    plt.show()

def plot_histograms(predictions, trues):
    p, y = np.array(predictions), np.array(trues)

    plt.hist(p[y == 0], bins=20, range=(0, 1), alpha=0.6, label="blaga")
    plt.hist(p[y == 1], bins=20, range=(0, 1), alpha=0.6, label="huda")
    plt.show()




