import matplotlib.pyplot as plt
import numpy as np

def plot_aucs(aucs, title='Validacijski AUC'):
    epochs = np.arange(1, len(aucs) + 1)
    plt.plot(epochs, aucs)
    plt.xlabel('epoha')
    plt.ylabel('AUC')
    plt.title(title)
    plt.show()

def plot_loss(losses, title="Učna izguba"):
    epochs = np.arange(1, len(losses) + 1)
    plt.plot(epochs, losses)
    plt.title(title)
    plt.xlabel('epohe')
    plt.ylabel('Izguba')
    plt.show()

def plot_roc(fpr, tpr, title='ROC krivulja'):
    plt.step(fpr, tpr, label='model')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.plot(np.array([0, 1]), np.array([0, 1]), linestyle='dashed', color='k', label='ugibanje')
    plt.scatter(0,1, color='r', label='popoln klasifikator')
    plt.legend()
    plt.title(title)
    plt.show()

def plot_histograms(predictions, trues, bins=20, title='Histogram napovedi glede na pravo vrednost'):
    p, y = np.array(predictions), np.array(trues)

    plt.hist(p[y == 0], bins=bins, range=(0, 1), alpha=0.6, label="blaga")
    plt.hist(p[y == 1], bins=bins, range=(0, 1), alpha=0.6, label="huda")
    plt.legend()
    plt.title(title)
    plt.show()




