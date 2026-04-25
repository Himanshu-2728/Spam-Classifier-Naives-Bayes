import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("spam.csv" , encoding="latin-1")


vectorizer = CountVectorizer(analyzer='word' , ngram_range=(1 , 2))
x = vectorizer.fit_transform(list(df["v2"]))
features = vectorizer.get_feature_names_out()
y = df['v1'].map({"ham": "not spam" , "spam":"spam"})


x_train , x_test , y_train , y_test = train_test_split(x , y , random_state = 1 , test_size = 0.3)

model = MultinomialNB()
model.fit(x_train , y_train)

score = model.score(x_test , y_test)

print("Accuracy: " , score)

samples = [
            "Congratulations!!! You have WON a FREE lottery worth ₹10,00,000. Click here now to claim your reward before it expires!",
            "URGENT: Your bank account will be suspended. Verify your details immediately to avoid permanent closure.",
            "Hey, are you free this evening? We might win the match today and get free snacks if everything goes well.",
            "Hi, I found a great opportunity for us to collaborate on a project. It could help us learn new skills and earn some extra experience."
           ]

result = model.predict(vectorizer.transform(samples).toarray())
print(result)