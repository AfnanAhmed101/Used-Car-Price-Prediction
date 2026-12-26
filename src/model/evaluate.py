from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_squared_error, r2_score

def evaluate(y_test, y_pred):
    rmse = root_mean_squared_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    scores = {
        "rmse" : rmse,
        "mse" : mse,
        "mae" : mae,
        "r2" : r2
    }

    return scores



