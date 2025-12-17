import numpy as np

class DummyModel:
    def predict(self, X):
        results = []
        for rainfall, pop_density in X:
            if rainfall > 100 or pop_density > 1000:
                results.append(2)  # High
            elif rainfall > 50 or pop_density > 500:
                results.append(1)  # Medium
            else:
                results.append(0)  # Low
        return np.array(results)

    def predict_proba(self, X):
        probs = []
        for rainfall, pop_density in X:
            if rainfall > 100 or pop_density > 1000:
                probs.append([0.1, 0.9])
            elif rainfall > 50 or pop_density > 500:
                probs.append([0.3, 0.7])
            else:
                probs.append([0.9, 0.1])
        return np.array(probs)
