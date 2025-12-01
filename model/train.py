import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import os

from .model import HybridInflationModel
from .data_processor import DataProcessor


class EconomicDataset(Dataset):
    def __init__(self, numerical_data, text_data, targets, sequence_length=3):
        self.numerical_data = numerical_data
        self.text_data = text_data
        self.targets = targets
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.numerical_data) - self.sequence_length

    def __getitem__(self, idx):
        numerical_seq = self.numerical_data[idx:idx + self.sequence_length]
        text_seq = self.text_data[idx + self.sequence_length - 1]
        target = self.targets[idx + self.sequence_length]

        return {
            'numerical': torch.FloatTensor(numerical_seq),
            'text': torch.FloatTensor(text_seq),
            'target': torch.FloatTensor([target])
        }


class ModelTrainer:
    def __init__(self, model_save_path="data/models/inflation_model.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_save_path = model_save_path
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        self.data_processor = DataProcessor()

    def create_data_loaders(self, numerical_data, text_data, targets, sequence_length=3, batch_size=2):
        """Создание DataLoader'ов"""
        dataset = EconomicDataset(numerical_data, text_data, targets, sequence_length)

        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader

    def train(self, epochs=30, learning_rate=0.001):
        """Обучение модели"""
        print("🚀 Начинаем обучение модели...")

        # Подготовка данных
        numerical_data, text_data, targets = self.data_processor.prepare_training_data()

        # Создание DataLoader'ов
        train_loader, val_loader = self.create_data_loaders(numerical_data, text_data, targets)

        # Инициализация модели с меньшими размерами
        numerical_input_size = numerical_data.shape[1]
        text_embedding_size = text_data.shape[1]

        self.model = HybridInflationModel(
            numerical_input_size=numerical_input_size,
            text_embedding_size=text_embedding_size,
            hidden_size=32,
            num_layers=1
        ).to(self.device)

        # Оптимизатор и функция потерь
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        criterion = nn.MSELoss()

        train_losses = []
        val_losses = []

        print(f"📊 Размеры данных:")
        print(f"   - Числовые данные: {numerical_data.shape}")
        print(f"   - Текстовые эмбеддинги: {text_data.shape}")
        print(f"   - Целевые значения: {targets.shape}")
        print(f"   - Размер батча: {train_loader.batch_size}")
        print(f"   - Устройство: {self.device}")

        for epoch in range(epochs):
            # Обучение
            self.model.train()
            train_loss = 0

            for batch in train_loader:
                numerical = batch['numerical'].to(self.device)
                text = batch['text'].to(self.device)
                targets_batch = batch['target'].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(numerical, text)
                loss = criterion(outputs, targets_batch)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            # Валидация
            self.model.eval()
            val_loss = 0
            predictions = []
            actuals = []

            with torch.no_grad():
                for batch in val_loader:
                    numerical = batch['numerical'].to(self.device)
                    text = batch['text'].to(self.device)
                    targets_batch = batch['target'].to(self.device)

                    outputs = self.model(numerical, text)
                    loss = criterion(outputs, targets_batch)
                    val_loss += loss.item()

                    predictions.extend(outputs.cpu().numpy())
                    actuals.extend(targets_batch.cpu().numpy())

            train_losses.append(train_loss / len(train_loader))
            val_losses.append(val_loss / len(val_loader))

            if epoch % 10 == 0 or epoch == epochs - 1:
                mae = mean_absolute_error(actuals, predictions)
                print(f'Epoch {epoch:2d}: Train Loss: {train_losses[-1]:.4f}, '
                      f'Val Loss: {val_losses[-1]:.4f}, MAE: {mae:.4f}')

        # Финальная оценка
        self._final_evaluation(actuals, predictions)

        # Сохранение модели
        self._save_model()

        print("✅ Обучение завершено!")
        return self.model

    def _final_evaluation(self, actuals, predictions):
        """Финальная оценка модели"""
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mean_squared_error(actuals, predictions))

        print(f"\n📊 Финальные результаты:")
        print(f"   MAE (Средняя абсолютная ошибка): {mae:.3f}%")
        print(f"   RMSE (Среднеквадратичная ошибка): {rmse:.3f}%")
        print(f"   Средняя точность прогноза: {max(0, 100 - mae):.1f}%")

        self._plot_results(actuals, predictions)

    def _plot_results(self, actuals, predictions):
        """Визуализация результатов"""
        plt.figure(figsize=(12, 6))

        periods = range(len(actuals))

        plt.plot(periods, actuals, label='Фактическая инфляция', marker='o', linewidth=2, markersize=6)
        plt.plot(periods, predictions, label='Прогноз модели', marker='x', linewidth=2, markersize=6)

        plt.xlabel('Период валидации')
        plt.ylabel('Инфляция (%)')
        plt.title('Сравнение прогнозов и фактических значений инфляции')
        plt.legend()
        plt.grid(True, alpha=0.3)

        mae = mean_absolute_error(actuals, predictions)
        plt.text(0.02, 0.98, f'MAE: {mae:.3f}%', transform=plt.gca().transAxes,
                 bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8),
                 verticalalignment='top')

        plt.tight_layout()
        plt.show()

    def _save_model(self):
        """Сохранение модели"""
        if self.model is not None:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler': self.data_processor.get_scaler(),
                'text_processor': self.data_processor.get_text_processor(),
                'model_config': {
                    'numerical_input_size': 3,
                    'text_embedding_size': 312,
                    'hidden_size': 32,
                    'num_layers': 1
                }
            }, self.model_save_path)
            print(f"✅ Модель сохранена в {self.model_save_path}")