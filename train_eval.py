import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def train_model(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=64, lr=1e-3, patience=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                            batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Evaluare pe setul de validare
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item() * len(yb))
        val_loss = sum(val_losses) / len(y_val)

        # Mecanism Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_lstm_rul.pth")
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Oprire timpurie la epoca {epoch} (Val MSE: {best_val_loss:.2f})")
                break

def mc_dropout_predict_and_evaluate(model, X_test, y_test, T=50):
    device = next(model.parameters()).device
    model.eval()
    # Activăm explicit straturile Dropout în timpul inferenței pentru MC Dropout
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    x_tensor = torch.tensor(X_test).to(device)
    preds = []
    with torch.no_grad():
        for _ in range(T):
            preds.append(model(x_tensor).cpu().numpy())

    preds = np.stack(preds, axis=0)          # Dimensiune: (T=50, 100)
    mu = preds.mean(axis=0)                  # Predicția RUL finală
    sigma = preds.std(axis=0)                # Incertitudinea (deviația standard)

    # Intervalul de încredere de 95%
    lower = mu - 1.96 * sigma
    upper = mu + 1.96 * sigma

    # Metrici punctuale (RMSE și Scorul asimetric NASA)
    diff = mu - y_test
    rmse = np.sqrt(np.mean(diff ** 2))
    nasa_score = np.sum(np.where(diff < 0, np.exp(-diff / 13.0) - 1, np.exp(diff / 10.0) - 1))

    # Metrici de incertitudine (PICP și MPIW)
    picp = np.mean((y_test >= lower) & (y_test <= upper)) * 100.0
    mpiw = np.mean(upper - lower)

    print(f"RMSE: {rmse:.2f} | NASA Score: {nasa_score:.1f} | PICP (95%): {picp:.1f}% | MPIW: {mpiw:.2f}")
    return mu, sigma, lower, upper