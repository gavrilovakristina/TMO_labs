
# 1. Импорт библиотек

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# 2. Настройка веб-приложения

st.set_page_config(
    page_title="Демонстрация модели машинного обучения",
    layout="wide"
)

st.title("Демонстрация модели машинного обучения")
st.subheader("Классификация цветов ириса методом дерева решений")

st.write(
    "Веб-приложение позволяет задавать гиперпараметры "
    "дерева решений, обучать модель и анализировать "
    "результаты классификации."
)


# 3. Загрузка и описание датасета

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

data = X.copy()
data["Вид ириса"] = iris.target_names[y]

st.header("1. Исходные данные")

st.write("Набор данных: Iris")
st.write("Количество объектов:", len(X))
st.write("Количество признаков:", X.shape[1])
st.write("Количество классов:", len(iris.target_names))

st.dataframe(data.head(10))


# 4. Настройка гиперпараметров модели

st.sidebar.header("Гиперпараметры модели")

max_depth = st.sidebar.slider(
    "Максимальная глубина дерева",
    min_value=1,
    max_value=10,
    value=3
)

criterion = st.sidebar.selectbox(
    "Критерий разбиения",
    ["gini", "entropy"]
)

min_samples_split = st.sidebar.slider(
    "Минимальное число объектов для разбиения узла",
    min_value=2,
    max_value=20,
    value=2
)

min_samples_leaf = st.sidebar.slider(
    "Минимальное число объектов в листе",
    min_value=1,
    max_value=10,
    value=1
)

test_size = st.sidebar.slider(
    "Доля тестовой выборки",
    min_value=0.1,
    max_value=0.5,
    value=0.3,
    step=0.05
)


# 5. Разделение данных и обучение модели

if st.sidebar.button("Обучить модель"):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion=criterion,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)

    st.success("Модель успешно обучена!")

    # 6. Оценка качества модели

    st.header("2. Результаты обучения")

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy (обучение)", f"{train_accuracy:.2%}")
    col2.metric("Accuracy (тестирование)", f"{test_accuracy:.2%}")
    col3.metric("F1-мера", f"{f1:.4f}")

    st.write("Размер обучающей выборки:", len(X_train))
    st.write("Размер тестовой выборки:", len(X_test))

    # 7. Построение матрицы ошибок

    st.header("3. Матрица ошибок")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2]
    )

    fig1, ax1 = plt.subplots(figsize=(7, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
        ax=ax1
    )

    ax1.set_xlabel("Предсказанный класс")
    ax1.set_ylabel("Фактический класс")

    fig1.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    # 8. Визуализация важности признаков

    st.header("4. Важность признаков")

    importance = pd.Series(
        model.feature_importances_,
        index=iris.feature_names
    ).sort_values()

    fig2, ax2 = plt.subplots(figsize=(8, 4))

    importance.plot(
        kind="barh",
        color="steelblue",
        ax=ax2
    )

    ax2.set_xlabel("Важность признака")
    ax2.set_ylabel("Признак")

    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # 9. Визуализация дерева решений

    st.header("5. Дерево решений")

    fig3, ax3 = plt.subplots(figsize=(18, 8))

    plot_tree(
        model,
        feature_names=iris.feature_names,
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax3
    )

    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

else:
    st.info(
        "Задайте параметры модели в боковой панели "
        "и нажмите кнопку «Обучить модель»."
    )
