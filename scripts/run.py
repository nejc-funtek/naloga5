from scripts.train import Training
from scripts.test import Testing
from scripts.model import ModelCT
import json
import os

if __name__ == '__main__': 

    main_path_to_data = "/data/PSUF_naloge/5-naloga/processed" # mapa v kateri se nahajajo vsi procesirani podatki
    path_to_model = "trained_models/testrun123" # mapa v katero se bo shranilo: utezi naucenega modela, auc in loss med ucenjem
    
    # Nalozimo sezname za ucno, validacijsko in testno mnozico
    with open(os.path.join(main_path_to_data, "train_info.json")) as f:
        train_info = json.load(f)
    with open(os.path.join(main_path_to_data, "val_info.json")) as f:
        valid_info = json.load(f)
    with open(os.path.join(main_path_to_data, "test_info.json")) as f:
        test_info = json.load(f)

    # Izberemo model
    my_model = ModelCT()

    # Nastavimo hiperparametre v slovarju
    hyperparameters = {}
    hyperparameters['learning_rate'] = 0.2e-3 # learning rate
    hyperparameters['weight_decay'] = 0.0001 # weight decay
    hyperparameters['total_epoch'] = 10 # total number of epochs
    hyperparameters['multiplicator'] = 0.95 # each epoch learning rate is decreased on LR*multiplicator
    
    # Ustvarimo ucni in testni razred
    TrainClass = Training(main_path_to_data)
    TestClass = Testing(main_path_to_data)

    # Naucimo model za izbrane hiperparametre
    aucs, losses = TrainClass.train(train_info, valid_info, my_model, hyperparameters, path_to_model)

    # Utezi naucenega modela
    path_to_model_weights = os.path.join(path_to_model, "trained_model_weights.pth")
    
    # Testiramo nas model na testni mnozici
    auc, fpr, tpr, thresholds, trues, predictions = TestClass.test(test_info, my_model, path_to_model_weights)

    print("Test set AUC result: ", auc)