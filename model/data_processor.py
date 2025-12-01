import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from transformers import BertTokenizer, BertModel
import torch
import warnings

warnings.filterwarnings('ignore')


class TextProcessor:
    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained('cointegrated/rubert-tiny2')
        self.model = BertModel.from_pretrained('cointegrated/rubert-tiny2')
        self.model.eval()

    def preprocess_text(self, text):
        if pd.isna(text) or text == '':
            text = "нет данных"
        return str(text)[:512]

    def get_text_embedding(self, text):
        try:
            processed_text = self.preprocess_text(text)
            inputs = self.tokenizer(processed_text, return_tensors='pt',
                                    max_length=128, padding='max_length', truncation=True)

            with torch.no_grad():
                outputs = self.model(**inputs)
                embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()

            return embedding
        except Exception as e:
            print(f"Ошибка обработки текста: {e}")
            return np.zeros(312)


class DataProcessor:
    def __init__(self):
        self.text_processor = TextProcessor()
        self.scaler = StandardScaler()

    def load_historical_data(self):
        """Загрузка исторических данных инфляции"""
        # Реальные данные инфляции в России 2018-2024
        inflation_data = [
            {'date': '2018-01-01', 'inflation': 2.2, 'key_rate': 7.75, 'oil_price': 69.0},
            {'date': '2018-06-01', 'inflation': 2.3, 'key_rate': 7.25, 'oil_price': 77.0},
            {'date': '2019-01-01', 'inflation': 5.0, 'key_rate': 7.75, 'oil_price': 54.0},
            {'date': '2019-06-01', 'inflation': 4.7, 'key_rate': 7.50, 'oil_price': 65.0},
            {'date': '2020-01-01', 'inflation': 2.4, 'key_rate': 6.25, 'oil_price': 66.0},
            {'date': '2020-06-01', 'inflation': 3.3, 'key_rate': 4.50, 'oil_price': 41.0},
            {'date': '2021-01-01', 'inflation': 5.2, 'key_rate': 4.25, 'oil_price': 51.0},
            {'date': '2021-06-01', 'inflation': 6.5, 'key_rate': 5.50, 'oil_price': 75.0},
            {'date': '2022-01-01', 'inflation': 8.7, 'key_rate': 8.50, 'oil_price': 79.0},
            {'date': '2022-06-01', 'inflation': 15.9, 'key_rate': 9.50, 'oil_price': 122.0},
            {'date': '2023-01-01', 'inflation': 11.8, 'key_rate': 7.50, 'oil_price': 85.0},
            {'date': '2023-06-01', 'inflation': 8.5, 'key_rate': 7.50, 'oil_price': 75.0},
            {'date': '2024-01-01', 'inflation': 6.3, 'key_rate': 16.0, 'oil_price': 77.0},
            {'date': '2024-06-01', 'inflation': 5.1, 'key_rate': 16.0, 'oil_price': 82.0},
        ]

        df = pd.DataFrame(inflation_data)
        df['date'] = pd.to_datetime(df['date'])
        df['usd_rate'] = 60 + 20 * np.sin(np.arange(len(df)) * 0.5) + np.random.normal(0, 5, len(df))

        return df

    def prepare_training_data(self):
        """Подготовка данных для обучения"""
        print("📊 Подготовка данных для обучения...")

        # Загрузка исторических данных
        historical_data = self.load_historical_data()

        # Числовые признаки
        numerical_features = historical_data[['usd_rate', 'key_rate', 'oil_price']].values
        numerical_features_scaled = self.scaler.fit_transform(numerical_features)

        # Создаем демо-новости для каждого периода
        news_samples = [
            "Центробанк повысил ключевую ставку для борьбы с инфляцией",
            "Курс доллара стабилизировался на текущих уровнях",
            "Цены на нефть выросли на мировых рынках",
            "Инфляционные ожидания населения снизились",
            "Потребительские цены продолжают расти"
        ]

        # Эмбеддинги для текстов
        text_embeddings = []
        for _ in range(len(historical_data)):
            random_news = np.random.choice(news_samples)
            embedding = self.text_processor.get_text_embedding(random_news)
            text_embeddings.append(embedding)

        text_embeddings = np.array(text_embeddings)

        # Целевая переменная
        targets = historical_data['inflation'].values

        self.dates = historical_data['date'].values

        print(f"✅ Данные подготовлены: {len(historical_data)} записей")
        return numerical_features_scaled, text_embeddings, targets

    def get_scaler(self):
        return self.scaler

    def get_text_processor(self):
        return self.text_processor

    def load_real_time_data(self):
        """Загрузка актуальных данных для прогнозирования"""
        try:
            from data_collection.data_collector import DataCollector
            collector = DataCollector()

            # Получаем текущий экономический снимок
            snapshot = collector.get_current_economic_snapshot()

            if snapshot:
                print("📊 Текущие экономические показатели:")
                print(f"   - Ключевая ставка: {snapshot['key_rate']}%")
                print(f"   - Инфляция: {snapshot['inflation']}%")
                print(f"   - Курс USD/RUB: {snapshot['usd_rate']} руб.")
                print(f"   - Цена нефти: {snapshot['oil_price']}$")

                return snapshot
            else:
                print("⚠️ Не удалось загрузить текущие данные")
                return None

        except Exception as e:
            print(f"❌ Ошибка загрузки актуальных данных: {e}")
            return None