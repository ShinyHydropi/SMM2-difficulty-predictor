import json
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


def evaluate_model(network, loader, device, return_metrics=False):
    network.eval()
    losses, preds, labs = [], [], []
    loss_function = nn.BCELoss()
    with torch.no_grad():
        for batch in loader:
            prediction = network(batch, device=device)
            label = batch['label'].to(device)
            losses.append(loss_function(prediction, label).item())
            preds.append(prediction.cpu())
            labs.append(label.cpu())
    preds, labs = torch.cat(preds), torch.cat(labs)
    error = preds - labs
    ss_tot = ((labs - labs.mean()) ** 2).sum()
    r2 = (1 - (error ** 2).sum() / ss_tot).item() if ss_tot > 0 else float('nan')
    network.train()
    if return_metrics:
        metrics = {'bce': float(nn.functional.binary_cross_entropy(preds, labs)),
                   'r2': r2, 'mae': error.abs().mean().item(),
                   'rmse': error.square().mean().sqrt().item(),
                   'within_5pp': (error.abs() <= .05).float().mean().item(),
                   'ideal_bce': float(nn.functional.binary_cross_entropy(labs, labs))}
        return losses, r2, metrics
    return losses, r2


def train_network(network, loader, validation, device, epochs=60, lr=1e-3,
                  scheduler=False, weight_decay=0.0):
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3) if scheduler else None
    loss_function = nn.BCELoss()
    train_loss_history, val_loss_history, r2_scores, metrics_history = [], [], [], []
    best_val_loss, best_epoch = float('inf'), -1
    prefix = f'{network.name()}_{epochs}_{lr}'
    for epoch in range(epochs):
        network.train()
        batch_loss = []
        for batch in loader:
            optimizer.zero_grad()
            loss = loss_function(network(batch, device=device), batch['label'].to(device))
            loss.backward()
            optimizer.step()
            batch_loss.append(loss.item())
        train_loss_history.append(float(np.mean(batch_loss)))
        losses, r2, metrics = evaluate_model(network, validation, device, return_metrics=True)
        val_loss_history.append(float(np.mean(losses)))
        r2_scores.append(r2)
        metrics_history.append(metrics)
        if val_loss_history[-1] < best_val_loss:
            best_val_loss, best_epoch = val_loss_history[-1], epoch
            torch.save(network.state_dict(), prefix + '.pt')
        if schedule is not None:
            schedule.step(val_loss_history[-1])
        print(f'Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss_history[-1]:.4f} | '
              f'Val Loss: {val_loss_history[-1]:.4f} | R²: {r2:.4f} | '
              f'MAE: {metrics["mae"]:.4f} | LR: {optimizer.param_groups[0]["lr"]:.6f}')
    steps = range(1, epochs + 1)
    for suffix, ylabel, curves in [('', 'BCE loss', [(train_loss_history, 'Train'), (val_loss_history, 'Validation')]),
                                    ('_r2', 'R²', [(r2_scores, 'Validation')]),
                                    ('_mae', 'Mean absolute error', [([m['mae'] for m in metrics_history], 'Validation')])]:
        plt.figure(figsize=(8, 5))
        for values, label in curves:
            plt.plot(steps, values, label=label)
        plt.axvline(best_epoch + 1, linestyle='--', label=f'Best validation epoch ({best_epoch + 1})')
        plt.xlabel('Epoch')
        plt.ylabel(ylabel)
        plt.title(f'{network.name()} - {ylabel}')
        plt.legend()
        plt.grid(alpha=.25)
        plt.tight_layout()
        plt.savefig(prefix + suffix + '.png', dpi=300)
        plt.close()
    results = {'best epoch': best_epoch, 'best epoch (1-indexed)': best_epoch + 1, 'best validation loss': best_val_loss,
               'best validation R^2': r2_scores[best_epoch], 'final train loss': train_loss_history[-1],
               'final validation loss': val_loss_history[-1], 'final validation R^2': r2_scores[-1],
               'train_loss_history': train_loss_history, 'val_loss_history': val_loss_history,
               'r2_scores': r2_scores, 'validation_metrics': metrics_history}
    with open(prefix + '.json', 'w', encoding='utf-8') as file:
        json.dump(results, file, indent=4)
    print(f'Best epoch: {best_epoch + 1}/{epochs} | Val Loss: {best_val_loss:.4f} | R²: {r2_scores[best_epoch]:.4f}')
    print(f'Saved weights: {prefix}.pt')
    return train_loss_history, val_loss_history, r2_scores
