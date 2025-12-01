import torch
import torch.nn as nn


class HybridInflationModel(nn.Module):
    def __init__(self, numerical_input_size, text_embedding_size, hidden_size=64, num_layers=2):
        super(HybridInflationModel, self).__init__()

        # Ветвь для числовых данных (LSTM)
        self.numerical_lstm = nn.LSTM(
            input_size=numerical_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        # Ветвь для текстовых данных (проще - линейные слои вместо CNN)
        self.text_fc1 = nn.Linear(text_embedding_size, 64)
        self.text_fc2 = nn.Linear(64, 32)
        self.text_dropout = nn.Dropout(0.3)

        # Объединенные слои
        combined_size = hidden_size + 32

        self.fc1 = nn.Linear(combined_size, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, numerical, text):
        # Обработка числовых данных через LSTM
        lstm_out, (hidden, cell) = self.numerical_lstm(numerical)
        numerical_features = hidden[-1]  # Берем последний скрытый состояние

        # Обработка текстовых данных через полносвязные слои
        text_features = self.relu(self.text_fc1(text))
        text_features = self.text_dropout(text_features)
        text_features = self.relu(self.text_fc2(text_features))
        text_features = self.text_dropout(text_features)

        # Объединение признаков
        combined = torch.cat([numerical_features, text_features], dim=1)

        # Полносвязные слои
        x = self.relu(self.fc1(combined))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x