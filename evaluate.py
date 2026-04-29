import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

def evaluate_models(models_dict, val_ds, class_names):
    for name, model in models_dict.items():
        print(f"\nClassification Report for {name}:")
        y_true = []
        y_pred = []

        for images, labels in val_ds:
            preds = model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred.extend(np.argmax(preds, axis=1))
            
        print(classification_report(y_true, y_pred, target_names=class_names))

def plot_metric(histories, metric, title, ylabel):
    plt.figure(figsize=(12, 8))
    for name, history in histories.items():
        plt.plot(history.history[metric], label=name, linewidth=2)
    plt.title(title, fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def plot_all_histories(histories):
    plot_metric(histories, 'accuracy', 'Train Accuracy Comparison', 'Accuracy')
    plot_metric(histories, 'val_accuracy', 'Validation Accuracy Comparison', 'Validation Accuracy')
    plot_metric(histories, 'loss', 'Train Loss Comparison', 'Loss')
    plot_metric(histories, 'val_loss', 'Validation Loss Comparison', 'Validation Loss')