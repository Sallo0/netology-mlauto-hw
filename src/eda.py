import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.config import REPORTS_DIR, TRAIN_DATA

def run_eda():
    # Генерация визуализаций для отчета
    print("Запуск EDA и генерация графиков...")
    if not os.path.exists(TRAIN_DATA):
        print("Обучающие данные не найдены. Сначала запустите ETL.")
        return

    df = pd.read_csv(TRAIN_DATA)

    # 1. Распределение целевой переменной
    plt.figure(figsize=(8, 6))
    sns.countplot(x='target', data=df, palette='viridis')
    plt.title('Распределение оттока клиентов')
    plt.savefig(os.path.join(REPORTS_DIR, 'target_distribution.png'))
    plt.close()

    # 2. Тепловая карта корреляции
    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include=['number']).corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm')
    plt.title('Тепловая карта корреляции признаков')
    plt.savefig(os.path.join(REPORTS_DIR, 'correlation_heatmap.png'))
    plt.close()

    # 3. Распределение возраста в зависимости от оттока
    plt.figure(figsize=(10, 6))
    sns.kdeplot(data=df, x='Age', hue='target', fill=True)
    plt.title('Распределение возраста по статусу оттока')
    plt.savefig(os.path.join(REPORTS_DIR, 'age_vs_churn.png'))
    plt.close()

    print(f"Графики сохранены в {REPORTS_DIR}")

if __name__ == "__main__":
    run_eda()
