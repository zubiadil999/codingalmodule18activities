from sklearn import tree

# 1. Dataset Taiyar Karna
# Features: [Weight in grams, Texture (1 for Smooth, 0 for Bumpy)]
features = [[140, 1], [130, 1], [150, 0], [170, 0]]

# Labels: [0 for Apple, 1 for Orange]
labels = [0, 0, 1, 1]

# 2. Classifier Model Chunna (Decision Tree)
clf = tree.DecisionTreeClassifier()

# 3. Model ko Train karna (Fitting the data)
clf = clf.fit(features, labels)

# 4. Prediction karna (Output Classifier in action)
# Maan lo ek naya fruit hai jiska weight 160g hai aur texture bumpy (0) hai
weight = 160
texture = 0
prediction = clf.predict([[weight, texture]])

# 5. Result Display karna
if prediction == 0:
    print(f"Result: For weight {weight}g and texture {texture}, the Output is Apple 🍎")
else:
    print(
        f"Result: For weight {weight}g and texture {texture}, the Output is Orange 🍊"
    )
