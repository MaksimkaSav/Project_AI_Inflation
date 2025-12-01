import torch
import numpy as np
import os
from datetime import datetime
from .model import HybridInflationModel


class Predictor:
    def __init__(self, model_path="data/models/inflation_model.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.text_processor = None

        self.load_model()

    def load_model(self):
        """Загрузка обученной модели"""
        try:
            if not os.path.exists(self.model_path):
                print(f"❌ Файл модели не найден: {self.model_path}")
                print("💡 Сначала обучите модель (опция 2 в меню)")
                return False

            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)

            model_config = checkpoint.get('model_config', {
                'numerical_input_size': 3,
                'text_embedding_size': 312,
                'hidden_size': 32,
                'num_layers': 1
            })

            self.model = HybridInflationModel(
                numerical_input_size=model_config['numerical_input_size'],
                text_embedding_size=model_config['text_embedding_size'],
                hidden_size=model_config['hidden_size'],
                num_layers=model_config['num_layers']
            ).to(self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.scaler = checkpoint['scaler']
            self.text_processor = checkpoint['text_processor']

            self.model.eval()
            print(f"✅ Модель загружена из {self.model_path}")
            return True

        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False

    def predict(self, usd_rate, key_rate, oil_price, news_text):
        """Прогнозирование инфляции"""
        if self.model is None:
            if not self.load_model():
                raise ValueError("Модель не загружена! Сначала обучите модель.")

        try:
            numerical_data = np.array([[usd_rate, key_rate, oil_price]])
            numerical_scaled = self.scaler.transform(numerical_data)

            text_embedding = self.text_processor.get_text_embedding(news_text)

            with torch.no_grad():
                numerical_tensor = torch.FloatTensor(numerical_scaled).unsqueeze(0).to(self.device)
                text_tensor = torch.FloatTensor(text_embedding).unsqueeze(0).to(self.device)

                prediction = self.model(numerical_tensor, text_tensor)

            result = prediction.cpu().numpy()[0][0]

            print(f"🔍 Детали прогноза:")
            print(f"   - Входные данные: USD={usd_rate}, ставка={key_rate}%, нефть={oil_price}$")
            print(f"   - Новость: {news_text[:80]}...")
            print(f"   - Результат: {result:.2f}%")

            return result

        except Exception as e:
            print(f"❌ Ошибка при прогнозировании: {e}")
            raise

    def predict_current_inflation(self, news_text=None):
        """Прогнозирование инфляции на основе актуальных данных"""
        try:
            from data_collection.cbr_loader import CBRLoader
            cbr_loader = CBRLoader()
            economic_data = cbr_loader.get_actual_economic_data()

            if not economic_data:
                print("❌ Не удалось загрузить актуальные данные")
                return None

            if news_text is None:
                news_text = "Центробанк сохраняет денежно-кредитную политику для контроля инфляции"

            prediction = self.predict(
                economic_data['usd_rate'],
                economic_data['key_rate'],
                economic_data['oil_price'],
                news_text
            )

            print(f"\n🎯 ПРОГНОЗ ИНФЛЯЦИИ")
            print("=" * 50)
            print(f"📅 Дата анализа: {economic_data['date']}")
            print(f"💱 Валютный курс: {economic_data['usd_rate']} RUB/USD")
            print(f"🏦 Ключевая ставка ЦБ: {economic_data['key_rate']}%")
            print(f"🛢️ Цена нефти Brent: {economic_data['oil_price']} USD/барр.")
            print(f"📈 Текущая инфляция: {economic_data['inflation']}%")
            print(f"📰 Новостной контекст: {news_text}")
            print("=" * 50)
            print(f"🔮 ПРОГНОЗИРУЕМАЯ ИНФЛЯЦИЯ: {prediction:.2f}%")

            return prediction

        except Exception as e:
            print(f"❌ Ошибка прогнозирования: {e}")
            return None

    def get_model_info(self):
        """Информация о модели"""
        if self.model is None:
            return "Модель не загружена"

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        info = f"""
🤖 ИНФОРМАЦИЯ О МОДЕЛИ:
   • Архитектура: Гибридная нейросеть (LSTM + Fully Connected)
   • Всего параметров: {total_params:,}
   • Обучаемые параметры: {trainable_params:,}
   • Устройство вычислений: {self.device}
   • Числовые признаки: 3 (USD/RUB, ключевая ставка, нефть Brent)
   • Текстовые признаки: 312 (BERT-эмбеддинги)
   • Статус: {'✅ ОБУЧЕНА' if self.model else '❌ НЕ ЗАГРУЖЕНА'}
        """
        return info