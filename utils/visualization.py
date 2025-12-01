import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


class Visualization:
    """Класс для визуализации результатов"""

    @staticmethod
    def plot_training_history(train_losses, val_losses):
        """Визуализация истории обучения"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_predictions_comparison(dates, actuals, predictions):
        """Сравнение прогнозов и фактических значений"""
        plt.figure(figsize=(12, 6))

        plt.plot(dates, actuals, label='Фактическая инфляция', marker='o', linewidth=2)
        plt.plot(dates, predictions, label='Прогноз модели', marker='x', linewidth=2)

        plt.xlabel('Дата')
        plt.ylabel('Инфляция (%)')
        plt.title('Сравнение прогнозов и фактических значений инфляции')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_feature_importance(features, importance):
        """Визуализация важности признаков"""
        plt.figure(figsize=(10, 6))
        y_pos = np.arange(len(features))

        plt.barh(y_pos, importance)
        plt.yticks(y_pos, features)
        plt.xlabel('Важность признака')
        plt.title('Важность признаков для прогнозирования инфляции')
        plt.tight_layout()
        plt.show()