import torch
import time


def train_model(model, criterion, optimizer, train_loader, val_loader, num_epochs=10):
    model = model.cuda()
    best_accuracy = 0.0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        num_batches = 0

        for i, (inputs, targets, masks, mask_names) in enumerate(train_loader):  # 修改这里，增加mask_names

            inputs, targets = inputs.cuda(), targets.cuda()

            if targets.dim() == 1:
                targets = targets.view(-1, 1)

            targets = targets.repeat(1, 2)

            inputs = inputs.float()


            running_loss += loss.item()
            num_batches += 1

            print(f'Epoch {epoch + 1}/{num_epochs}, Batch {i + 1}, Loss: {loss.item():.4f}')

        epoch_loss = running_loss / num_batches
        model.eval()
        with torch.no_grad():
            val_loader = get_data_loader(image_dir='datasets/crack/Images', mask_dir='datasets/crack/Masks', batch_size=train_loader.batch_size, train=False)
            val_loss, val_accuracy, val_precision, val_recall, val_fscore = evaluate_model(model, val_loader, criterion)

        print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, '
              f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, '
              f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, '
              f'Val F1 Score: {val_fscore:.4f}')
