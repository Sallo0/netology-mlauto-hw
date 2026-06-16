import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import logging
from src.config import CHURN_DATA, POPULATION_DATA, OUTPUT_DIR, TRAIN_DATA, TEST_DATA

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ETLPipeline:
    def __init__(self, churn_path=CHURN_DATA, population_path=POPULATION_DATA):
        self.churn_path = churn_path
        self.population_path = population_path
        self.df = None

    def extract(self):
        # Загрузка данных из CSV файлов
        logger.info(f"Загрузка данных из {self.churn_path}...")
        churn_df = pd.read_csv(self.churn_path)
        pop_df = pd.read_csv(self.population_path)
        
        # Объединение наборов данных по почтовому индексу
        self.df = pd.merge(churn_df, pop_df, on='Zip Code', how='left')
        logger.info(f"Данные извлечены и объединены. Формат: {self.df.shape}")
        return self.df

    def transform(self):
        # Преобразование данных
        logger.info("Преобразование данных...")
        if self.df is None:
            raise ValueError("Данные не извлечены. Сначала вызовите extract().")

        # Обработка пропущенных значений
        cols_to_fix = ['Offer', 'Internet Type', 'Avg Monthly GB Download', 'Multiple Lines', 
                       'Internet Service', 'Online Security', 'Online Backup', 'Device Protection Plan', 
                       'Premium Tech Support', 'Streaming TV', 'Streaming Movies', 'Streaming Music', 
                       'Unlimited Data']
        
        for col in cols_to_fix:
            if self.df[col].dtype == 'object':
                self.df[col] = self.df[col].fillna('None')
            else:
                self.df[col] = self.df[col].fillna(0)

        # Определение целевой переменной (отток)
        self.df = self.df[self.df['Customer Status'] != 'Joined']
        self.df['target'] = (self.df['Customer Status'] == 'Churned').astype(int)

        # Удаление неинформативных признаков
        cols_to_drop = ['Customer ID', 'Customer Status', 'Churn Category', 'Churn Reason', 'Zip Code']
        self.df = self.df.drop(columns=cols_to_drop)

        logger.info(f"Преобразование завершено. Формат: {self.df.shape}")
        return self.df

    def load(self, output_dir=OUTPUT_DIR):
        # Сохранение обработанных данных
        logger.info(f"Сохранение данных в {output_dir}...")
        
        train_df, test_df = train_test_split(self.df, test_size=0.2, random_state=42, stratify=self.df['target'])
        
        train_df.to_csv(TRAIN_DATA, index=False)
        test_df.to_csv(TEST_DATA, index=False)
        logger.info("Данные успешно сохранены.")

if __name__ == "__main__":
    etl = ETLPipeline()
    etl.extract()
    etl.transform()
    etl.load()
