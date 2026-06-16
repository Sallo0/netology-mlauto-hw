import pandas as pd
import numpy as np
from flaml import automl
import mlflow
import mlflow.sklearn
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import os
import joblib
import logging
from src.config import TRAIN_DATA, TEST_DATA, EXPERIMENT_NAME, TIME_BUDGET, PRIMARY_METRIC, MODEL_PATH

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train():
    # 1. Загрузка данных
    logger.info("Загрузка обработанных данных...")
    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)

    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']
    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']

    # 2. Настройка MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run():
        logger.info(f"Запуск AutoML обучения (Бюджет: {TIME_BUDGET} сек.)...")
        
        # 3. Инициализация и запуск AutoML
        model = automl.AutoML()
        settings = {
            "time_budget": TIME_BUDGET,
            "metric": PRIMARY_METRIC,
            "task": 'classification',
            "log_file_name": 'logs/automl.log',
            "seed": 42,
        }

        model.fit(X_train=X_train, y_train=y_train, **settings)

        # 4. Оценка модели
        logger.info("Оценка лучшей модели...")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba)
        }

        logger.info(f"Метрики: {metrics}")

        # 5. Логирование в MLflow
        if model.best_config:
            mlflow.log_params(model.best_config)
        mlflow.log_metrics(metrics)
        
        # Сохранение модели локально и в MLflow
        joblib.dump(model.model.estimator, MODEL_PATH)
        mlflow.sklearn.log_model(model.model.estimator, "model")
        
        logger.info(f"Модель сохранена в {MODEL_PATH} и залогирована в MLflow.")

if __name__ == "__main__":
    train()
