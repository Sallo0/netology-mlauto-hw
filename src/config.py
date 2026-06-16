import os
from dotenv import load_dotenv

load_dotenv()

# Пути проекта
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
LOG_DIR = os.path.join(BASE_DIR, 'logs')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Файлы
CHURN_DATA = os.getenv('CHURN_DATA', os.path.join(DATA_DIR, 'telecom_customer_churn.csv'))
POPULATION_DATA = os.getenv('POPULATION_DATA', os.path.join(DATA_DIR, 'telecom_zipcode_population.csv'))
TRAIN_DATA = os.path.join(OUTPUT_DIR, 'train.csv')
TEST_DATA = os.path.join(OUTPUT_DIR, 'test.csv')
MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.joblib')

# Настройки AutoML
TIME_BUDGET = int(os.getenv('TIME_BUDGET', 60))
PRIMARY_METRIC = os.getenv('PRIMARY_METRIC', 'f1')
EXPERIMENT_NAME = os.getenv('EXPERIMENT_NAME', 'Customer_Churn_AutoML')

# Создание необходимых директорий
for d in [OUTPUT_DIR, MODEL_DIR, LOG_DIR, REPORTS_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)
