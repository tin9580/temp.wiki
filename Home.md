from pathlib import Path, PosixPath
import numpy as np
import pandas as pd
import logging
from datetime import date
from joblib import dump

from sklearn.datasets import load_boston
from sklearn.pipeline import Pipeline, make_union
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from tpot.builtins import StackingEstimator
from sklearn.model_selection import train_test_split

from airflow.hooks.postgres_hook import PostgresHook
from airflow.contrib.hooks.mongo_hook import MongoHook


SEED = 42
MODEL_PATH = 'dags/ml_project/models/'

np.random.seed(SEED)


def training():
    """
    Get data, build pipeline, train the model.
    """
    src=PostgresHook(
        postgres_conn_id='dev_postgres'
    )
    pand = src.get_pandas_df("SELECT * FROM interaction LIMIT 1;")
    logging.info(f'### DATAFRAME: {pand}')

    mongo=MongoHook(conn_id='mongo')
    col = mongo.get_collection('test', 'humanaM')
    for items in col.find():
        logging.info(f'### COLECCION: {items}')


    x_train, x_test, y_train, y_test = _get_data()
    model = _build_ml_pipeline(x_train)

    model.fit(x_train, y_train)
    _save_model(model, Path(MODEL_PATH))
    return pand


def _get_data():
    """
    Use the toy dataset from sklearn.
    (https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_boston.html)
    :return:
    """
    data = load_boston()

    df = pd.DataFrame(data=data['data'], columns=data['feature_names'])
    # set the category type for the categorical properties
    df.CHAS = df.CHAS.astype(np.int16).astype('category')
    df.RAD = df.RAD.astype(np.int16).astype('category')

    # get target values
    target = data['target']
    logging.info(f'### Data shape: {df.shape}')

    # train_test split
    x_train, x_test, y_train, y_test = train_test_split(df, target, random_state=SEED)
    return x_train, x_test, y_train, y_test


def _build_ml_pipeline(df: pd.DataFrame) -> Pipeline:
    """
    Builds ML pipeline using sklearn.
    :param df: the data frame of the features.
    :return Pipeline:
    """
    features_numerical = list(df.select_dtypes(include=['float64']).columns)
    features_categorical = list(df.select_dtypes(include=['category']).columns)

    logging.info(f'### A number of numerical features: {len(features_numerical)}')
    logging.info(f'### A number of categorical features: {len(features_categorical)}')

    # transformers
    transformer_numerical = Pipeline(steps=[('scaler', StandardScaler())])
    transformer_categorical = Pipeline(steps=[('ohe', OneHotEncoder(handle_unknown='ignore'))])

    # processor
    preprocessor = ColumnTransformer(transformers=[('numerical', transformer_numerical, features_numerical),
                                                 ('categorical', transformer_categorical, features_categorical)])

    # regressors
    stacking = StackingEstimator(estimator=GradientBoostingRegressor(alpha=0.8, learning_rate=0.1, loss='quantile',
                                                                     max_depth=3, max_features=1.0, min_samples_leaf=2,
                                                                     min_samples_split=17, n_estimators=100, subsample=0.4))
    # full pipeline
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('stack', stacking),
                            ('random_f', RandomForestRegressor(bootstrap=False, max_features=0.15,
                                         min_samples_split=4, n_estimators=100))])

    return model


def _save_model(model: Pipeline, model_path: PosixPath):
    """
    Saves the trained model with the sufix of the current day in the name of the file.
    :param model:
    :param model_path:
    :return:
    """
    path = model_path.joinpath(f'model_{date.today().isoformat()}.joblib')
    dump(model, path)