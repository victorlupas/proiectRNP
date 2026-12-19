import torch
import torch.nn as nn

class LSTM_RUL_MC(nn.Module):
    def __init__(self, input_size=14, hidden_1=64, hidden_2=32, dropout_p=0.2):
        super().__init__()
        # Primul strat LSTM procesează întreaga secvență temporală (W = 30)
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden_1, batch_first=True)
        self.drop1 = nn.Dropout(p=dropout_p)

        # Al doilea strat LSTM extrage reprezentarea compactă a degradării
        self.lstm2 = nn.LSTM(input_size=hidden_1, hidden_size=hidden_2, batch_first=True)
        self.drop2 = nn.Dropout(p=dropout_p)

        # Blocul complet conectat de regresie către valoarea scalară RUL
        self.fc1 = nn.Linear(hidden_2, 16)
        self.relu = nn.ReLU()
        self.fc_out = nn.Linear(16, 1)

    def forward(self, x):
        # x are dimensiunea (Batch, 30, 14)
        out, _ = self.lstm1(x)
        out = self.drop1(out)

        out, _ = self.lstm2(out)
        # Reținem doar starea ascunsă de la ultimul pas temporal (t = 30)
        out = self.drop2(out[:, -1, :])

        out = self.relu(self.fc1(out))
        rul_pred = self.fc_out(out).squeeze(-1)  # Ieșire: (Batch,)
        return rul_pred