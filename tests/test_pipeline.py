import pytest
import pandas as pd
import os
import joblib
from src.predict import predict
from src.etl import ETLPipeline

def test_etl_files_exist():
    # Проверка наличия выходных файлов ETL
    assert os.path.exists('outputs/train.csv')
    assert os.path.exists('outputs/test.csv')

def test_data_integrity():
    # Проверка целостности данных (отсутствие пропусков в таргете)
    train_df = pd.read_csv('outputs/train.csv')
    assert train_df['target'].isnull().sum() == 0
    assert sorted(train_df['target'].unique()) == [0, 1]

def test_model_inference():
    # Проверка работы инференса модели
    model_path = 'models/best_model.joblib'
    assert os.path.exists(model_path)
    
    test_df = pd.read_csv('outputs/test.csv')
    X_test = test_df.drop(columns=['target'])
    
    sample = X_test.head(5)
    preds = predict(model_path, sample)
    
    assert len(preds) == 5
    assert all(p in [0, 1] for p in preds)

def test_etl_transform_logic():
    # Проверка логики преобразования в классе ETL
    etl = ETLPipeline()
    df_extracted = etl.extract()
    assert not df_extracted.empty
    
    df_transformed = etl.transform()
    assert 'target' in df_transformed.columns
    assert 'Customer ID' not in df_transformed.columns
