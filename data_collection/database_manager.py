import sqlite3
import pandas as pd
import os
from datetime import datetime


class DatabaseManager:
    def __init__(self, db_path="data/economic_data.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

    def create_tables(self):
        """Создание таблиц в базе данных"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Таблица для курсов валют
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS currency_rates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                currency TEXT,
                name TEXT,
                value REAL,
                nominal INTEGER,
                collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица для новостей
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT,
                title TEXT,
                link TEXT,
                published TEXT,
                summary TEXT,
                collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица для экономических показателей
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS economic_indicators (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                key_rate REAL,
                inflation REAL,
                gdp_growth REAL,
                unemployment REAL,
                collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def save_currency_data(self, df):
        """Сохранение данных о валютах"""
        conn = self._get_connection()
        df.to_sql('currency_rates', conn, if_exists='append', index=False)
        conn.close()

    def save_news_data(self, df):
        """Сохранение новостей"""
        conn = self._get_connection()
        df.to_sql('news', conn, if_exists='append', index=False)
        conn.close()

    def save_economic_data(self, data):
        """Сохранение экономических показателей"""
        conn = self._get_connection()
        df = pd.DataFrame([data])
        df.to_sql('economic_indicators', conn, if_exists='append', index=False)
        conn.close()

    def get_training_data(self):
        """Получение данных для обучения"""
        conn = self._get_connection()

        # Загрузка объединенных данных
        query = """
        SELECT date, key_rate, inflation, gdp_growth, unemployment
        FROM economic_indicators
        ORDER BY date
        """
        economic_data = pd.read_sql_query(query, conn)

        # Загрузка новостей
        news_query = "SELECT published, title FROM news ORDER BY published"
        news_data = pd.read_sql_query(news_query, conn)

        conn.close()

        return economic_data, news_data

    def get_data_stats(self):
        """Статистика по данным в базе"""
        conn = self._get_connection()
        cursor = conn.cursor()

        stats = {}
        cursor.execute("SELECT COUNT(*) FROM currency_rates")
        stats['currency_records'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM news")
        stats['news_records'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM economic_indicators")
        stats['economic_records'] = cursor.fetchone()[0]

        conn.close()
        return stats

    def _get_connection(self):
        """Получение соединения с базой данных"""
        return sqlite3.connect(self.db_path)