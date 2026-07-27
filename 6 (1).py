import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("Titanic-Dataset.csv")

# data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
X = data[['Pclass', 'Age', 'Fare', 'SibSp', 'Parch']]
X = X.fillna(X.median())
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred)*100)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
