import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from src.preprocessing.preprocess import create_preprocesser
from sklearn.pipeline import Pipeline
from src.features.build_features import build_features


def load_data():
    df = pd.read_csv("data/raw/used_cars.csv")
    df = build_features(df)
    return df


def split_data(df):
    X = df.drop(columns = ["price"])
    Y = df["price"]

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=42, test_size=0.2)

    return X_train, X_test, Y_train, Y_test





def create_model(X_train, Y_train):

    params = {'subsample': 1.0,
                'n_estimators': 500,
                'min_child_weight': 1,
                'max_depth': 3,
                'learning_rate': 0.2,
                'gamma': 0.3,
                'colsample_bytree': 0.6}


    
    numericals = X_train.select_dtypes(include=["int64", "float64"]).columns
    categorics = X_train.select_dtypes(include=["object"]).columns


    transformer = create_preprocesser(numericals, categorics)
    xgb_model = Pipeline([
        ("transformer", transformer),
        ("model", XGBRegressor(**params))
    ])

    xgb_model.fit(X_train, Y_train)

    return xgb_model



def train():
    X_train, X_test, Y_train, Y_test =  split_data(load_data())
    return create_model(X_train, Y_train), X_test, Y_test


def predict(model, X_test):
    return model.predict(X_test)