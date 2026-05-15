import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.compose import TransformedTargetRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KC House Price Predictor",
    page_icon="🏡",
    layout="wide",
)

st.title("🏡 King County House Price Predictor")
st.markdown("Upload your dataset, train the SVM model, and predict house prices.")

# ── Helper functions ─────────────────────────────────────────────────────────
def feature_engineering(data):
    data = data.copy()

    data["date"] = pd.to_datetime(data["date"])

    data["sale_year"] = data["date"].dt.year
    data["sale_month"] = data["date"].dt.month
    data["house_age"] = data["sale_year"] - data["yr_built"]

    data["is_renovated"] = (data["yr_renovated"] > 0).astype(int)

    data = data.drop(["id", "date"], axis=1)

    return data


def cap_outliers(data):
    data = data.copy()

    for col in data.select_dtypes(include=np.number).columns:

        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        data[col] = data[col].clip(lower, upper)

    return data


# ── Dynamic Preprocessor ─────────────────────────────────────────────────────
class DynamicPreprocessor(TransformerMixin, BaseEstimator):

    def fit(self, X, y=None):

        self.numeric_features_ = X.drop("zipcode", axis=1).columns.tolist()

        self.categorical_features_ = ["zipcode"]

        self.ct_ = ColumnTransformer([
            ("num", StandardScaler(), self.numeric_features_),
            ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_features_),
        ])

        self.ct_.fit(X)

        return self

    def transform(self, X):

        return self.ct_.transform(X)


# ── Build Pipeline ───────────────────────────────────────────────────────────
def build_pipeline():

    feature_transformer = FunctionTransformer(feature_engineering)

    outlier_transformer = FunctionTransformer(cap_outliers)

    inner_pipeline = Pipeline([
        ("feature_engineering", feature_transformer),

        ("outlier_capping", outlier_transformer),

        ("preprocessing", DynamicPreprocessor()),

        ("pca", PCA(
            n_components=30,
            random_state=42
        )),

        ("svm", SVR())
    ])

    model = TransformedTargetRegressor(
        regressor=inner_pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    return model


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload kc_house_data.csv",
    type=["csv"]
)

test_size = st.sidebar.slider(
    "Test set size",
    0.1,
    0.4,
    0.2,
    0.05
)

run_gridsearch = st.sidebar.checkbox(
    "Run GridSearchCV (slow)",
    value=False
)

MODEL_PATH = "svm_house_price_model.pkl"
COLUMNS_PATH = "model_columns.pkl"

# ── Main Flow ────────────────────────────────────────────────────────────────
if uploaded_file is None:
    st.info("👈 Upload the KC house dataset from the sidebar to get started.")
    st.stop()


# ── Load Data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    return pd.read_csv(file)


df = load_data(uploaded_file)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 EDA",
    "🏋️ Train Model",
    "📈 Evaluate",
    "🔮 Predict"
])

# ── TAB 1 – EDA ──────────────────────────────────────────────────────────────
with tab1:

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing", int(df.isnull().sum().sum()))

    st.dataframe(df.head(10), use_container_width=True)

    # Price Distribution
    st.subheader("Price Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(df["price"], kde=True, ax=ax)

    ax.set_title("Distribution of House Prices")

    st.pyplot(fig)

    plt.close()

    # Scatter + Boxplot
    col_a, col_b = st.columns(2)

    with col_a:

        st.subheader("Price vs Living Area")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.scatterplot(
            data=df.sample(min(2000, len(df))),
            x="sqft_living",
            y="price",
            alpha=0.4,
            ax=ax
        )

        ax.set_title("Price vs sqft_living")

        st.pyplot(fig)

        plt.close()

    with col_b:

        st.subheader("Price by Grade")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.boxplot(
            data=df,
            x="grade",
            y="price",
            ax=ax
        )

        ax.set_title("Price by Grade")

        st.pyplot(fig)

        plt.close()

    # Heatmap
    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12, 8))

    corr = df.select_dtypes(include=np.number).corr()

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    st.pyplot(fig)

    plt.close()

    # Geographical Distribution
    st.subheader("Geographical Price Distribution")

    fig, ax = plt.subplots(figsize=(8, 5))

    sc = ax.scatter(
        df["long"],
        df["lat"],
        c=df["price"],
        cmap="viridis",
        alpha=0.4,
        s=5
    )

    plt.colorbar(sc, ax=ax, label="Price")

    ax.set_title("Geographical Price Distribution")

    st.pyplot(fig)

    plt.close()

# ── TAB 2 – Train Model ──────────────────────────────────────────────────────
with tab2:

    st.subheader("Train the SVM Model")

    if st.button("🚀 Train Model"):

        X = df.drop("price", axis=1)

        y = df["price"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )

        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test

        model = build_pipeline()

        # ── GridSearch ───────────────────────────────────────────────────────
        if run_gridsearch:

            param_grid = {
                "regressor__svm__kernel": ["rbf"],
                "regressor__svm__C": [10, 50, 100],
                "regressor__svm__gamma": ["scale", 0.01],
                "regressor__svm__epsilon": [0.1, 0.2],
            }

            with st.spinner("Running GridSearchCV..."):

                gs = GridSearchCV(
                    model,
                    param_grid,
                    cv=3,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                    verbose=0
                )

                gs.fit(X_train, y_train)

            best_model = gs.best_estimator_

            st.success(f"Best params: {gs.best_params_}")

        else:

            with st.spinner("Training SVM model..."):

                model.set_params(
                    regressor__svm__kernel="rbf",
                    regressor__svm__C=50,
                    regressor__svm__gamma="scale",
                    regressor__svm__epsilon=0.1,
                )

                model.fit(X_train, y_train)

            best_model = model

        # ── Save Model ───────────────────────────────────────────────────────
        joblib.dump(best_model, MODEL_PATH)

        joblib.dump(
            X_train.columns.tolist(),
            COLUMNS_PATH
        )

        st.session_state["model"] = best_model
        st.session_state["trained"] = True

        st.success("✅ Model trained and saved!")

    elif os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):

        if "model" not in st.session_state:

            st.session_state["model"] = joblib.load(MODEL_PATH)

            st.session_state["trained"] = True

            X = df.drop("price", axis=1)

            y = df["price"]

            _, X_test, _, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=42
            )

            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

        st.info("✅ Previously trained model loaded.")

# ── TAB 3 – Evaluate ─────────────────────────────────────────────────────────
with tab3:

    st.subheader("Model Evaluation")

    if not st.session_state.get("trained"):

        st.warning("Train the model first.")

    else:

        model = st.session_state["model"]

        X_test = st.session_state["X_test"]

        y_test = st.session_state["y_test"]

        with st.spinner("Generating predictions..."):

            y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        r2 = r2_score(y_test, y_pred)

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", f"${mae:,.0f}")

        c2.metric("RMSE", f"${rmse:,.0f}")

        c3.metric("R²", f"{r2:.4f}")

        # Actual vs Predicted
        col_x, col_y = st.columns(2)

        with col_x:

            fig, ax = plt.subplots(figsize=(6, 5))

            ax.scatter(
                y_test,
                y_pred,
                alpha=0.4,
                s=10
            )

            ax.set_xlabel("Actual Price")
            ax.set_ylabel("Predicted Price")

            ax.set_title("Actual vs Predicted")

            mn = min(y_test.min(), y_pred.min())
            mx = max(y_test.max(), y_pred.max())

            ax.plot([mn, mx], [mn, mx], "r--", lw=1)

            st.pyplot(fig)

            plt.close()

        # Residuals
        with col_y:

            residuals = y_test.values - y_pred

            fig, ax = plt.subplots(figsize=(6, 5))

            sns.histplot(
                residuals,
                kde=True,
                ax=ax
            )

            ax.set_title("Residuals Distribution")

            st.pyplot(fig)

            plt.close()

        # PCA Variance
        try:

            pca = model.regressor_.named_steps["pca"]

            st.subheader("PCA Explained Variance")

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.plot(
                np.cumsum(
                    pca.explained_variance_ratio_
                )
            )

            ax.set_xlabel("Number of Components")

            ax.set_ylabel("Cumulative Explained Variance")

            ax.set_title("PCA Explained Variance")

            ax.axhline(
                0.95,
                color="red",
                linestyle="--",
                label="95%"
            )

            ax.legend()

            st.pyplot(fig)

            plt.close()

            st.caption(
                f"Components: {pca.n_components_} | "
                f"Variance explained: "
                f"{pca.explained_variance_ratio_.sum():.3f}"
            )

        except:
            pass

# ── TAB 4 – Predict ──────────────────────────────────────────────────────────
with tab4:

    st.subheader("🔮 Predict a Single House Price")

    if not st.session_state.get("trained"):

        st.warning("Train the model first.")

    else:

        sample = df.drop("price", axis=1).iloc[0]

        with st.form("predict_form"):

            c1, c2, c3 = st.columns(3)

            date = c1.text_input(
                "Date (YYYYMMDD)",
                value=str(sample.get("date", "20141013T000000"))
            )

            bedrooms = c1.number_input(
                "Bedrooms",
                value=int(sample.get("bedrooms", 3)),
                min_value=0
            )

            bathrooms = c1.number_input(
                "Bathrooms",
                value=float(sample.get("bathrooms", 2.0)),
                step=0.25
            )

            sqft_living = c2.number_input(
                "Sqft Living",
                value=int(sample.get("sqft_living", 1800)),
                min_value=200
            )

            sqft_lot = c2.number_input(
                "Sqft Lot",
                value=int(sample.get("sqft_lot", 5000)),
                min_value=500
            )

            floors = c2.number_input(
                "Floors",
                value=float(sample.get("floors", 1.0)),
                step=0.5
            )

            waterfront = c3.selectbox(
                "Waterfront",
                [0, 1],
                index=int(sample.get("waterfront", 0))
            )

            view = c3.slider(
                "View (0-4)",
                0,
                4,
                int(sample.get("view", 0))
            )

            condition = c3.slider(
                "Condition (1-5)",
                1,
                5,
                int(sample.get("condition", 3))
            )

            grade = c1.slider(
                "Grade (1-13)",
                1,
                13,
                int(sample.get("grade", 7))
            )

            sqft_above = c1.number_input(
                "Sqft Above",
                value=int(sample.get("sqft_above", 1500)),
                min_value=0
            )

            sqft_basement = c2.number_input(
                "Sqft Basement",
                value=int(sample.get("sqft_basement", 0)),
                min_value=0
            )

            yr_built = c2.number_input(
                "Year Built",
                value=int(sample.get("yr_built", 1990)),
                min_value=1900,
                max_value=2015
            )

            yr_renovated = c3.number_input(
                "Year Renovated",
                value=int(sample.get("yr_renovated", 0)),
                min_value=0
            )

            zipcode = c3.number_input(
                "Zipcode",
                value=int(sample.get("zipcode", 98103))
            )

            lat = c1.number_input(
                "Latitude",
                value=float(sample.get("lat", 47.6)),
                format="%.4f"
            )

            long_ = c2.number_input(
                "Longitude",
                value=float(sample.get("long", -122.3)),
                format="%.4f"
            )

            sqft_living15 = c3.number_input(
                "Sqft Living15",
                value=int(sample.get("sqft_living15", 1800))
            )

            sqft_lot15 = c1.number_input(
                "Sqft Lot15",
                value=int(sample.get("sqft_lot15", 5000))
            )

            house_id = c2.number_input(
                "House ID",
                value=int(sample.get("id", 1000000)),
                min_value=0
            )

            submitted = st.form_submit_button("💰 Predict Price")

        if submitted:

            input_dict = {
                "id": house_id,
                "date": date,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "waterfront": waterfront,
                "view": view,
                "condition": condition,
                "grade": grade,
                "sqft_above": sqft_above,
                "sqft_basement": sqft_basement,
                "yr_built": yr_built,
                "yr_renovated": yr_renovated,
                "zipcode": zipcode,
                "lat": lat,
                "long": long_,
                "sqft_living15": sqft_living15,
                "sqft_lot15": sqft_lot15,
            }

            input_df = pd.DataFrame([input_dict])

            try:

                prediction = st.session_state["model"].predict(input_df)[0]

                st.success(
                    f"### 💵 Predicted Price: "
                    f"**${prediction:,.0f}**"
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")