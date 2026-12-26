from src.model import train, evaluate


model, X_test, Y_test = train.train()
pred = train.predict(model, X_test)

scores = evaluate.evaluate(Y_test, pred)
print(scores)

