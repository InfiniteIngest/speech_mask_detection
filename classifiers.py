from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from itertools import product
from catboost import CatBoostClassifier

from experiment_facil import SEED


# name, model, apply scaling:
def basic_models():
    # kNN with Euclidean dist (std uniform weights):
    k_vals = (3, 7, 15)
    knn = [('knn', KNeighborsClassifier(n_neighbors=k, metric='euclidean'), True) for k in k_vals]

    # Linear SVM w primal formulation (bc nr of samples is bigger than nr of features):
    linear_svm = [('linear_svm', LinearSVC(C=1, dual=False, max_iter=10000, random_state=SEED), True)]

    # RBF SVM:
    C_vals = (0.1, 1, 10) # Different controls.
    gamma_vals = ('scale',0.1) # RBF kernel coef.
    rbf_svm = [('rbf_svm', SVC(C=c, kernel='rbf', gamma=gam, cache_size=512), True) for c, gam in product(C_vals, gamma_vals)] # product => every possible comb

    result = knn + linear_svm + rbf_svm
    return result


def catboost_model():
    # Catboost:
    configs = [(4, 0.08), (6, 0.03)]
    catboost = [('catboost', CatBoostClassifier(
        depth=dpth,
        iterations=400,
        learning_rate=lr,
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=3,
    ), False) for dpth,lr in configs] # wout scaling

    return catboost


def fit_catboost(estimator, X_train, y_train):
    # Internal validation to stop Catboost from creating more trees:
    X_in, X_stop, y_in, y_stop = train_test_split(X_train, y_train,
                                                  test_size=0.15, # 15% of train db for stopping early.
                                                  stratify=y_train, # Keep same props in subset.
                                                  random_state=SEED)

    # Optimal nr of trees:
    early_stopping = clone(estimator)
    early_stopping.fit(X_in, y_in, eval_set=(X_stop, y_stop), earrly_stopping_rounds=30, use_best_model=True)
    best_iter = early_stopping.tree_count_

    # Train new model:
    result = clone(estimator)
    result.set_params(iterations=best_iter)
    result.fit(X_train, y_train)

    return result, best_iter