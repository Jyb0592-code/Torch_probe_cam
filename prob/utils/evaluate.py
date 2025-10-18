import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def evaluate_model(model, val_loader, criterion=None):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    print(f'Validation Loss: {running_loss / len(val_loader.dataset):.4f}, '
          f'Accuracy: {accuracy:.4f}, '
          f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {fscore:.4f}')
    return running_loss / len(val_loader.dataset), accuracy, precision, recall, fscore
