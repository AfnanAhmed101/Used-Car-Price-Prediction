from datetime import datetime


def create_car_age(df):
    df["car_age"] = datetime.now().year - df["model_year"]
    return df

def create_horse_power(df) :
    df["horsepower"] = df["engine"].str.extract(r"(\d+\.?\d*)HP").astype(float)
    return df


def create_displacement(df):
    df["displacement"] = (
    df["engine"]
    .str.extract(r"(\d+\.?\d*)L", expand=False)
    .astype(float)
)

    return df

def cylinder(df):
    cyl_v = df["engine"].str.extract(r"V(\d+)", expand=False)
    cyl_i = df["engine"].str.extract(r"I(\d+)", expand=False)
    cyl_word = df["engine"].str.extract(r"(\d+)\s*Cylinder", expand=False)


    df["cylinders"] = cyl_v.fillna(cyl_i).fillna(cyl_word).astype(float)

    return df

def engine_type(df):
    df["engine_type"] = df["engine"].str.extract(r"(Gasoline|Turbo|Electric|Flex Fuel|Diesel|Hybrid)",
    expand=False)

    df["engine_type"] = df["engine_type"].fillna("Unknown")

    return df

def convert_price(df):
    df["price"] = (
        df["price"]
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    return df

def convert_mileage(df):
    df["milage"] = (
        df["milage"]
        .astype(str)
        .str.replace("mi.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    return df

def build_features(df):
    df = create_car_age(df)
    df = create_horse_power(df)
    df = create_displacement(df)
    df = cylinder(df)
    df = engine_type(df)
    df = convert_price(df)
    df = convert_mileage(df)


    return df

