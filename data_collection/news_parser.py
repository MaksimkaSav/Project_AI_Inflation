import feedparser
import pandas as pd
from datetime import datetime
import time
import requests
from bs4 import BeautifulSoup


class NewsParser:
    def __init__(self):
        self.sources = [
            'https://www.rbc.ru/rssfeed',
            'https://www.vedomosti.ru/rss/news',
            'https://www.kommersant.ru/RSS/news.xml'
        ]

    def get_news_from_rss(self):
        """Парсинг новостей из RSS лент"""
        all_news = []

        for source in self.sources:
            try:
                print(f"📰 Загружаем новости из: {source}")
                feed = feedparser.parse(source)

                if not feed.entries:
                    print(f"   ⚠️  Новости не найдены")
                    continue

                for entry in feed.entries[:10]:  # Берем последние 10 новостей
                    news_item = {
                        'source': source,
                        'title': entry.get('title', 'Без заголовка'),
                        'link': entry.get('link', ''),
                        'published': entry.get('published', datetime.now().isoformat()),
                        'summary': entry.get('summary', ''),
                        'collected_at': datetime.now().isoformat()
                    }
                    all_news.append(news_item)

                print(f"   ✅ Загружено {len(feed.entries[:10])} новостей")
                time.sleep(1)  # Пауза между запросами

            except Exception as e:
                print(f"❌ Ошибка парсинга {source}: {e}")
                continue

        if not all_news:
            print("⚠️  RSS недоступен, создаем демо-новости")
            all_news = self._create_demo_news()

        df = pd.DataFrame(all_news)
        print(f"📊 Всего собрано новостей: {len(df)}")
        return df

    def _create_demo_news(self):
        """Создание демо-новостей если RSS недоступно"""
        news_samples = [
            "Центробанк повысил ключевую ставку для борьбы с инфляцией",
            "Курс доллара стабилизировался на текущих уровнях",
            "Цены на нефть выросли на мировых рынках",
            "Инфляционные ожидания населения снизились",
            "Потребительские цены продолжают расти",
            "Экономика демонстрирует устойчивый рост",
            "Курс рубля укрепился к основным валютам",
            "ЦБ сохраняет жесткую денежно-кредитную политику",
            "Инфляция ускорилась до максимальных значений",
            "Правительство вводит меры по сдерживанию цен"
        ]

        news_data = []
        for i in range(15):
            news_item = {
                'source': 'demo_source',
                'title': news_samples[i % len(news_samples)],
                'link': f'https://example.com/news/{i}',
                'published': datetime.now().isoformat(),
                'summary': 'Демо-новость для тестирования системы прогнозирования инфляции',
                'collected_at': datetime.now().isoformat()
            }
            news_data.append(news_item)

        return news_data