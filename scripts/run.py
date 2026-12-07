from scripts.train import Training
from scripts.test import Testing
from scripts.model import build_model, MODELS
import argparse
import json
import os
import sys

import numpy as np

if __name__ == '__main__':

    # Primer uporabe (iz korenske mape repozitorija):
    #   python -m scripts.run --model baseline --run-name baseline_lr2e-4
    #   python -m scripts.run --model avgpool --run-name avgpool_lr1e-3 --lr 1e-3
    parser = argparse.ArgumentParser(description="Ucenje in testiranje modela za klasifikacijo resnosti COVID-19.")
    parser.add_argument("--model", choices=list(MODELS), default="baseline", help="arhitektura iz scripts/model.py")
    parser.add_argument("--run-name", required=True, help="ime mape v trained_models/, kamor se shrani rezultat")
    parser.add_argument("--lr", type=float, default=0.2e-3, help="learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0001, help="weight decay")
    parser.add_argument("--epochs", type=int, default=10, help="total number of epochs")
    parser.add_argument("--multiplicator", type=float, default=0.95, help="each epoch learning rate is decreased on LR*multiplicator")
    parser.add_argument("--data", default="/data/PSUF_naloge/5-naloga/processed", help="mapa s procesiranimi podatki")
    args = parser.parse_args()

    main_path_to_data = args.data # mapa v kateri se nahajajo vsi procesirani podatki
    path_to_model = os.path.join("trained_models", args.run_name) # mapa v katero se bo shranilo: utezi naucenega modela, auc in loss med ucenjem

    # Ne prepisujemo obstojecih runov
    if os.path.exists(path_to_model):
        sys.exit(f"Mapa '{path_to_model}' ze obstaja. Izberi drugo --run-name ali jo najprej izbrisi.")
    os.makedirs(path_to_model)

<<<<<<< HEAD
=======
    main_path_to_data = "/data/PSUF_naloge/5-naloga/processed" # mapa v kateri se nahajajo vsi procesirani podatki
    path_to_model = "trained_models/given_CNN" # mapa v katero se bo shranilo: utezi naucenega modela, auc in loss med ucenjem
    
>>>>>>> d461708 (server_execution_fixes)
    # Nalozimo sezname za ucno, validacijsko in testno mnozico
    with open(os.path.join(main_path_to_data, "train_info.json")) as f:
        train_info = json.load(f)
    with open(os.path.join(main_path_to_data, "val_info.json")) as f:
        valid_info = json.load(f)
    with open(os.path.join(main_path_to_data, "test_info.json")) as f:
        test_info = json.load(f)

    # Izberemo model
    my_model = build_model(args.model)

    # Nastavimo hiperparametre v slovarju
    hyperparameters = {}
    hyperparameters['learning_rate'] = args.lr
    hyperparameters['weight_decay'] = args.weight_decay
    hyperparameters['total_epoch'] = args.epochs
    hyperparameters['multiplicator'] = args.multiplicator

    # Shranimo, s cim je bil ta run narejen (uporabijo ga tudi visualize_*.py skripte)
    with open(os.path.join(path_to_model, "config.json"), "w") as f:
        json.dump({"model": args.model, **hyperparameters}, f, indent=2)

    # Ustvarimo ucni in testni razred
    TrainClass = Training(main_path_to_data)
    TestClass = Testing(main_path_to_data)

    # Naucimo model za izbrane hiperparametre
    aucs, losses = TrainClass.train(train_info, valid_info, my_model, hyperparameters, path_to_model)

    # Utezi naucenega modela
    path_to_model_weights = os.path.join(path_to_model, "trained_model_weights.pth")

<<<<<<< HEAD
=======
    os.makedirs(path_to_model, exist_ok=True)
    
>>>>>>> d461708 (server_execution_fixes)
    # Testiramo nas model na testni mnozici
    auc, fpr, tpr, thresholds, trues, predictions = TestClass.test(test_info, my_model, path_to_model_weights)

    print("Test set AUC result: ", auc)

    # Shranimo rezultate na testni mnozici (za ROC krivuljo in porocilo)
    with open(os.path.join(path_to_model, "test_results.json"), "w") as f:
        json.dump({"test_auc": float(auc), "best_val_auc": float(max(aucs))}, f, indent=2)
    np.savez(os.path.join(path_to_model, "test_roc.npz"),
             fpr=fpr, tpr=tpr, thresholds=thresholds,
             trues=np.array(trues), predictions=np.array(predictions))
