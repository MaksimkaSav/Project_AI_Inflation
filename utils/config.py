class Config:
    """Конфигурация проекта"""

    # Пути к данным
    DATA_DIR = "data"
    RAW_DATA_DIR = "data/raw"
    PROCESSED_DATA_DIR = "data/processed"
    MODELS_DIR = "data/models"
    DATABASE_PATH = "data/economic_data.db"

    # Настройки модели
    SEQUENCE_LENGTH = 6
    BATCH_SIZE = 4
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    LEARNING_RATE = 0.001
    EPOCHS = 100

    # Настройки данных
    RSS_SOURCES = [
        'https://www.rbc.ru/rssfeed',
        'https://www.vedomosti.ru/rss/news',
        'https://www.kommersant.ru/RSS/news.xml'
    ]

    # Настройки API
    CBR_API_URL = "https://www.cbr-xml-daily.ru/daily_json.js"

    @classmethod
    def setup_directories(cls):
        """Создание необходимых директорий"""
        import os
        directories = [cls.DATA_DIR, cls.RAW_DATA_DIR, cls.PROCESSED_DATA_DIR, cls.MODELS_DIR]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)