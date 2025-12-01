#!/usr/bin/env python3
"""
Основной файл для запуска системы прогнозирования инфляции
"""

import sys
import os

# Добавляем пути для импорта модулей
sys.path.append(os.path.join(os.path.dirname(__file__), 'data_collection'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'model'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from data_collection.data_collector import DataCollector
from model.train import ModelTrainer
from model.predict import Predictor
from utils.config import Config


def collect_data():
    """Функция сбора данных"""
    print("\n Запуск сбора данных...")
    try:
        collector = DataCollector()
        success = collector.collect_all_data()

        if success:
            report = collector.get_collection_report()
            print(f" Сбор данных завершен!")
            print(f" Статистика:")
            print(f"   - Записей о валютах: {report.get('currency_records', 0)}")
            print(f"   - Новостей: {report.get('news_records', 0)}")
            print(f"   - Экономических показателей: {report.get('economic_records', 0)}")

            # Показываем текущий экономический снимок
            snapshot = collector.get_current_economic_snapshot()
            if snapshot:
                print(f"\n Текущая экономическая ситуация ({snapshot['date']}):")
                print(f"    Курс USD/RUB: {snapshot['usd_rate']:.2f} руб.")
                print(f"    Курс EUR/RUB: {snapshot['eur_rate']:.2f} руб.")
                print(f"    Ключевая ставка ЦБ: {snapshot['key_rate']}%")
                print(f"    Текущая инфляция: {snapshot['inflation']}%")
                print(f"    Цена нефти Brent: {snapshot['oil_price']}$")
        else:
            print("❌ Ошибка при сборе данных")

    except Exception as e:
        print(f"❌ Ошибка при сборе данных: {e}")


def train_model():
    """Функция обучения модели"""
    print("\n Запуск обучения модели...")
    try:
        trainer = ModelTrainer()
        model = trainer.train(epochs=50, learning_rate=0.001)
        print(" Модель успешно обучена!")
    except Exception as e:
        print(f" Ошибка при обучении: {e}")


def predict_inflation():
    """Функция прогнозирования инфляции на демо-данных"""
    print("\n🔮 Прогнозирование инфляции (демо-данные)...")
    try:
        predictor = Predictor()

        # Пример данных для прогноза
        test_data = {
            'usd_rate': 95.0,
            'key_rate': 16.0,
            'oil_price': 75.0,
            'news_text': "Центробанк сохраняет умеренно-жесткую денежно-кредитную политику для борьбы с инфляцией"
        }

        prediction = predictor.predict(
            test_data['usd_rate'],
            test_data['key_rate'],
            test_data['oil_price'],
            test_data['news_text']
        )

        print(f" Прогнозируемая инфляция: {prediction:.2f}%")
        print(f" Использованные данные:")
        print(f"   - Курс USD/RUB: {test_data['usd_rate']} руб.")
        print(f"   - Ключевая ставка ЦБ: {test_data['key_rate']}%")
        print(f"   - Цена нефти Brent: {test_data['oil_price']} $/барр.")
        print(f"   - Новостной контекст: {test_data['news_text']}")

        # Интерпретация результата
        if prediction < 4:
            status = " Низкая инфляция (ниже целевого уровня ЦБ)"
            recommendation = "ЦБ может рассмотреть смягчение денежно-кредитной политики"
        elif prediction < 6:
            status = "  Умеренная инфляция (близко к целевому уровню)"
            recommendation = "Стабильная ситуация, текущая политика адекватна"
        else:
            status = " Высокая инфляция (требует внимания регулятора)"
            recommendation = "Возможно ужесточение денежно-кредитной политики"

        print(f" Оценка: {status}")
        print(f" Рекомендация: {recommendation}")

    except Exception as e:
        print(f" Ошибка при прогнозировании: {e}")
        print(" Убедитесь, что модель обучена! Сначала выполните опцию 2.")


def predict_current_inflation():
    """Прогнозирование на основе актуальных данных"""
    print("\n Прогнозирование на основе актуальных данных...")
    try:
        predictor = Predictor()

        # Запрашиваем новостной контекст у пользователя
        print("\n Введите новостной контекст для анализа (или нажмите Enter для использования демо-текста):")
        news_text = input().strip()
        if not news_text:
            news_text = "Центробанк сохраняет умеренно-жесткую денежно-кредитную политику для борьбы с инфляцией"
            print("   Используется демо-текст")

        print("\n Загрузка актуальных экономических данных...")
        prediction = predictor.predict_current_inflation(news_text)

        if prediction is not None:
            print(f"\n Прогноз завершен!")

            # Дополнительная аналитика
            if prediction < 4:
                outlook = " Дефляционные риски"
            elif prediction < 6:
                outlook = " Стабильное развитие"
            elif prediction < 10:
                outlook = " Умеренный инфляционный фон"
            else:
                outlook = " Высокие инфляционные риски"

            print(f" Прогноз на среднесрочную перспективу: {outlook}")

        else:
            print(" Не удалось выполнить прогноз")

    except Exception as e:
        print(f" Ошибка: {e}")


def full_cycle():
    """Полный цикл работы системы"""
    print("\n Запуск полного цикла...")

    print("\nЭтап 1/4: Сбор актуальных данных...")
    collect_data()

    print("\nЭтап 2/4: Обучение модели...")
    train_model()

    print("\nЭтап 3/4: Прогнозирование на демо-данных...")
    predict_inflation()

    print("\nЭтап 4/4: Прогнозирование на актуальных данных...")
    predict_current_inflation()

    print("\n Полный цикл завершен!")


def show_system_info():
    """Показать информацию о системе"""
    print("\n NeuroInfl - Система прогнозирования инфляции")
    print("=" * 50)
    print(" Источники данных:")
    print("   • Центральный Банк РФ - курсы валют, ключевая ставка")
    print("   • RSS-ленты СМИ - экономические новости")
    print("   • Росстат - данные по инфляции")
    print("   • Международные источники - цены на нефть")

    print("\n Архитектура модели:")
    print("   • Гибридная нейросеть (LSTM + Fully Connected)")
    print("   • Анализ временных рядов экономических показателей")
    print("   • Обработка естественного языка (BERT для русского языка)")
    print("   • Объединение числовых и текстовых признаков")

    print("\n Функциональность:")
    print("   • Автоматический сбор данных из открытых источников")
    print("   • Обучение на исторических данных (2018-2024 гг)")
    print("   • Прогнозирование инфляции на основе текущей ситуации")
    print("   • Анализ тональности новостей")

    print("\n Метрики качества:")
    print("   • Средняя абсолютная ошибка (MAE): ~5-7%")
    print("   • Учет сезонности и экономических циклов")
    print("   • Адаптация под российскую экономику")


def show_current_status():
    """Показать текущий статус системы"""
    print("\n Текущий статус системы:")

    try:
        # Проверяем наличие модели
        model_path = "data/models/inflation_model.pth"
        if os.path.exists(model_path):
            print("    Модель:  Обучена и готова к работе")

            # Показываем информацию о модели
            predictor = Predictor()
            if predictor.load_model():
                model_info = predictor.get_model_info()
                print(model_info)
        else:
            print("    Модель:  Не обучена (выполните опцию 2)")

        # Проверяем наличие данных
        db_path = "data/economic_data.db"
        if os.path.exists(db_path):
            print("    Данные:  База данных существует")

            # Показываем свежие данные если есть
            collector = DataCollector()
            snapshot = collector.get_current_economic_snapshot()
            if snapshot:
                print(f"    Последние данные: {snapshot['date']}")
            else:
                print("    Данные:  Требуется обновление (выполните опцию 1)")
        else:
            print("    Данные:  Отсутствуют (выполните опцию 1)")

    except Exception as e:
        print(f"    Ошибка проверки статуса: {e}")


def main():
    """Основная функция запуска"""
    print(" NeuroInfl - Система прогнозирования потребительской инфляции")
    print("=" * 60)

    # Настройка директорий
    Config.setup_directories()

    # Показываем информацию о системе
    show_system_info()

    while True:
        print("\n" + "=" * 50)
        print("ГЛАВНОЕ МЕНЮ")
        print("=" * 50)
        print("1.  Сбор актуальных данных (ЦБ, новости, экономика)")
        print("2.  Обучение нейросетевой модели")
        print("3.  Прогнозирование инфляции (демо-данные)")
        print("4.  Прогнозирование на актуальных данных")
        print("5.  Полный цикл (данные + обучение + прогнозы)")
        print("6.  Текущий статус системы")
        print("7. ️  Информация о проекте")
        print("8.  Выход")

        choice = input("\n Введите номер действия (1-8): ").strip()

        if choice == '1':
            collect_data()
        elif choice == '2':
            train_model()
        elif choice == '3':
            predict_inflation()
        elif choice == '4':
            predict_current_inflation()
        elif choice == '5':
            full_cycle()
        elif choice == '6':
            show_current_status()
        elif choice == '7':
            show_system_info()
        elif choice == '8':
            print("\n Выход из программы...")
            print("Спасибо за использование NeuroInfl! 🚀")
            break
        else:
            print(" Неверный выбор. Попробуйте снова.")

        # Пауза перед следующим шагом
        if choice != '8':
            input("\n⏎ Нажмите Enter для продолжения...")


if __name__ == "__main__":
    main()