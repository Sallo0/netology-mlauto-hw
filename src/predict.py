import pandas as pd
import joblib
import os
import logging

logger = logging.getLogger(__name__)

def predict(model_path, data):
    # Загрузка модели и выполнение предсказания
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель не найдена по пути {model_path}")

    model = joblib.load(model_path)
    
    # Приведение входных данных к формату DataFrame
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    
    # Преобразование типов для категориальных признаков
    for col in data.columns:
        if data[col].dtype == 'object':
            data[col] = data[col].astype('category')

    preds = model.predict(data)
    return preds

if __name__ == "__main__":
    # Пример использования
    test_df = pd.read_csv('outputs/test.csv')
    sample = test_df.drop(columns=['target']).head(1)
    result = predict('models/best_model.joblib', sample)
    print(f"Предсказание: {result}")
