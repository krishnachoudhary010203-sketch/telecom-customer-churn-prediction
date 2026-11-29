import pandas as pd
df = pd.read_csv("Telco-Customer-Churn.csv")
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print(df["TotalCharges"].str.strip().eq("").sum())
empty_rows = df[df["TotalCharges"].str.strip() == ""]
print(empty_rows)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
print(df["TotalCharges"].isnull().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)
print(df["TotalCharges"].isnull().sum())
print(df["TotalCharges"].dtype)
print(df["Churn"].value_counts())
print(df.columns)
print(df["Contract"].value_counts())
print(df.select_dtypes(include=["object"]).columns)

x = df.drop(columns=["customerID","Churn"])
y = df["Churn"]
print(x.shape)
print(y.shape)

print(x.head())
print(y.head())

x = pd.get_dummies(x, columns = ["Contract"])
print(x.head())
print(x.shape)

print(x["Partner"].value_counts())
x["Partner"] = x["Partner"].map({"Yes":1,"No":0})
print(x["Partner"].value_counts())

print(x["Dependents"].value_counts())
x["Dependents"] = x ["Dependents"].map({"Yes":1,"No":0})
print(x["Dependents"].value_counts())

print(x["PhoneService"].value_counts())
x["PhoneService"] = x["PhoneService"].map({"Yes":1,"No":0})
print(x["PhoneService"].value_counts())

print(x["InternetService"].value_counts())
x = pd.get_dummies(x, columns = ["InternetService"])
print(x.head())
print(x.shape)

print(x["OnlineSecurity"].value_counts())
x = pd.get_dummies(x, columns = ["OnlineSecurity"],dtype = int)
print(x.head())

print(x["OnlineBackup"].value_counts())
x = pd.get_dummies(x, columns = ["OnlineBackup"],dtype = int)
print(x.head())

print(x["DeviceProtection"].value_counts())
x = pd.get_dummies(x, columns = ["DeviceProtection"],dtype = int)
print(x.head())

print(x["TechSupport"].value_counts())
x = pd.get_dummies(x, columns = ["TechSupport"],dtype = int)
print(x.head())

print(x["StreamingTV"].value_counts())
x = pd.get_dummies(x, columns = ["StreamingTV"],dtype = int)
print(x.head())

print(x["StreamingMovies"].value_counts())
x = pd.get_dummies(x, columns = ["StreamingMovies"],dtype = int)
print(x.head())

print(x["PaperlessBilling"].value_counts())
x["PaperlessBilling"] = x["PaperlessBilling"].map({"Yes":1,"No":0})

print(x["PaymentMethod"].value_counts())
x = pd.get_dummies(x, columns = ["PaymentMethod"])
print(x.head())

print(x["gender"].value_counts())
x["gender"] = x["gender"].map({"Male":1,"Female":0})
print(x.head())

print(x["MultipleLines"].value_counts())
x = pd.get_dummies(x, columns = ["MultipleLines"],dtype = int)
print(x.head())

print(x.select_dtypes(include=["object"]).columns)

print(x.dtypes.value_counts())

print(x.select_dtypes(include=["float64"]).columns)

print(x.isnull().sum().sum())
print(y.isnull().sum().sum())

y = y.map({"Yes":1,"No":0})
print(y.value_counts())
print(y.dtype)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
print(x_train.shape)
print(x_test.shape)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print(y_pred[:20])

from sklearn.metrics import accuracy_score, recall_score
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix:\n{cm}")

y_probability = model.predict_proba(x_test)
print(y_probability[:5])

recall_05 = recall_score(y_test,y_pred)
print("recall at 0.5 :",recall_05)

accuracy_05 = accuracy_score(y_test,y_pred)
print("accuracy at 0.5 :",accuracy_05)

precision_05 = metrics.precision_score(y_test,y_pred)
print("precision at 0.5 :",precision_05)

f1_05 = metrics.f1_score(y_test,y_pred)
print("f1 at 0.5 :",f1_05)

y_pred_03 = y_probability[:,1] >= 0.3
y_pred_03 = y_pred_03.astype(int)
print(y_pred_03[:20])

from sklearn.metrics import recall_score

recall_03 = recall_score(y_test,y_pred_03)
print("recall at 0.3 :",recall_03)

from sklearn import metrics
precision_03 = metrics.precision_score(y_test,y_pred_03)
print(precision_03)

f1_03 = metrics.f1_score(y_test,y_pred_03)
print(f1_03)

accuracy_03 = metrics.accuracy_score(y_test,y_pred_03)
print(accuracy_03)

y_pred_02 = (y_probability[:,1] >= 0.2).astype(int)
print(y_pred_02[:20])

recall_02 = metrics.recall_score(y_test,y_pred_02)
print(recall_02)

accuracy_02 = metrics.accuracy_score(y_test,y_pred_02)
print(accuracy_02)

precision_02 = metrics.precision_score(y_test,y_pred_02)
print(precision_02)

f1_02 = metrics.f1_score(y_test,y_pred_02)
print(f1_02)

precision_05 = metrics.precision_score(y_test,y_pred)
print(precision_05)

f1_05 = metrics.f1_score(y_test,y_pred)
print(f1_05)

cm_03 = metrics.confusion_matrix(y_test,y_pred_03)
print(f"Confusion Matrix at 0.3:\n{cm_03}")

clssification_report_03 = metrics.classification_report(y_test,y_pred_03)
print(clssification_report_03)

results = pd.DataFrame({"Threshold":[0.5,0.3,0.2],
                       "Accuracy":[accuracy_05,accuracy_03,accuracy_02],
                       "Recall":[recall_05,recall_03,recall_02],
                       "Precision":[precision_05,precision_03,precision_02],
                       "F1-Score":[f1_05,f1_03,f1_02]})
print(results)